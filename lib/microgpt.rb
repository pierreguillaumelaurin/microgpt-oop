require_relative 'kv_cache'
require_relative 'matrix'
require_relative 'transformer_block'
require_relative 'value'
require_relative 'vector'

class Tokenizer
  attr_reader :bos, :uniq_chars

  def initialize(text)
    @uniq_chars = text.chars.uniq
    @bos = @uniq_chars.length
  end

  def vocab_size
    @uniq_chars.length + 1 # 1 for bos
  end
end

class Model
  attr_reader :block_size, :random

  def initialize(tokenizer:, random: Random.new(42), n_layer: 1, n_embed: 16, block_size: 16,
                 n_head: 4)
    @tokenizer = tokenizer
    @random = random
    @vocab_size = tokenizer.vocab_size
    @n_layer = n_layer
    @n_embed = n_embed
    @block_size = block_size
    @n_head = n_head
    @head_dim = @n_embed / @n_head

    @wte = Matrix.random(@vocab_size, @n_embed, random:) # token embedding table
    @wpe = Matrix.random(@block_size, @n_embed, random:) # position embedding table
    @lm_head = Matrix.random(@vocab_size, @n_embed, random:) # project hidden state to next token logits

    @blocks = Array.new(n_layer) do
      TransformerBlock.new(n_embed:, n_head:, random:)
    end
  end

  def params
    [@wte, @wpe, @lm_head, *@blocks].flat_map(&:params)
  end

  def n_layers
    @blocks.length
  end

  def forward(token_id, pos_id, caches)
    hidden_state = @wte[token_id] + @wpe[pos_id]
    hidden_state = hidden_state.root_mean_square_normalization

    @blocks.each_with_index do |block, i|
      hidden_state = block.forward(hidden_state, caches[i])
    end

    @lm_head * hidden_state
  end

  def loss(doc)
    tokens = [@tokenizer.bos] + doc.each_char.map do |ch|
      @tokenizer.uniq_chars.index(ch)
    end + [@tokenizer.bos]
    sequence_length = [block_size, tokens.length - 1].min

    caches =
      new_caches
    # Build the computation graph all the way to the loss
    losses = []

    sequence_length.times do |pos_id|
      token_id = tokens[pos_id]
      target_id = tokens[pos_id + 1]
      logits = forward(token_id, pos_id, caches)
      probabilities = logits.softmax
      loss_target = probabilities[target_id].log * -1
      losses << loss_target
    end
    losses.sum / sequence_length
  end

  def train(docs, steps: 1000)
    learning_rate = 0.01
    beta1 = 0.85
    beta2 = 0.99
    epsilon_adam = 1e-8

    parameters = params
    first_moment_buffer = [0.0] * parameters.length
    second_moment_buffer = [0.0] * parameters.length

    last_loss = nil
    steps.times do |step|
      loss = self.loss(docs[step % docs.length])
      last_loss = loss.data
      loss.backward

      # Adam optimizer update: update the model parameters based on the corresponding gradients
      linear_learning_rate_decay = learning_rate * (1 - step.fdiv(steps))

      parameters.each_with_index do |param, i|
        first_moment_buffer[i] = (beta1 * first_moment_buffer[i]) + ((1 - beta1) * param.grad)
        second_moment_buffer[i] =
          (beta2 * second_moment_buffer[i]) + ((1 - beta2) * (param.grad**2))
        m_hat = first_moment_buffer[i] / (1 - (beta1**(step + 1)))
        v_hat = second_moment_buffer[i] / (1 - (beta2**(step + 1)))
        param.data -= linear_learning_rate_decay * m_hat / (Math.sqrt(v_hat) + epsilon_adam)
        param.grad = 0
      end
    end
    last_loss
  end

  def generate(temperature: 0.9)
    caches = new_caches
    token_id = @tokenizer.bos
    sample = []

    @block_size.times do |pos_id|
      logits = forward(token_id, pos_id, caches)
      probabilities = (logits * (1.0 / temperature)).softmax
      random = @random.rand

      token_id = probabilities.find_index do |p|
        (random -= p.data).negative?
      end || (probabilities.size - 1)

      break if token_id == @tokenizer.bos

      sample << @tokenizer.uniq_chars[token_id]
    end

    sample.join
  end

  private

  def new_caches
    Array.new(n_layers) { KVCache.new }
  end
end

return unless $PROGRAM_NAME == __FILE__

docs = File.readlines(File.join(__dir__, '../input.txt'), chomp: true).shuffle
tokenizer = Tokenizer.new(docs.join)
model = Model.new(tokenizer: tokenizer)
model.train(docs)

20.times do |i|
  puts "Sample #{i + 1}: #{model.generate}"
end
