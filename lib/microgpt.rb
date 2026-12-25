require_relative 'matrix'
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

Layer = Data.define(
  :attn_wq,
  :attn_wk,
  :attn_wv,
  :attn_wo,
  :mlp_fc1,
  :mlp_fc2
)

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

    @layers = Array.new(n_layer) do
      Layer.new(attn_wq: Matrix.random(n_embed, n_embed, random:),
                attn_wk: Matrix.random(n_embed, n_embed, random:),
                attn_wv: Matrix.random(n_embed, n_embed, random:),
                attn_wo: Matrix.random(n_embed, n_embed, random:),
                mlp_fc1: Matrix.random(4 * n_embed, n_embed, random:),
                mlp_fc2: Matrix.random(n_embed, 4 * n_embed, random:))
    end
  end

  def params
    layer_weights = @layers.map { |layer| layer.to_h.values }

    [@wte, @wpe, @lm_head, layer_weights].flatten.flat_map(&:params)
  end

  def n_layers
    @layers.length
  end

  def gpt(token_id, pos_id, keys, values)
    x = @wte[token_id] + @wpe[pos_id]
    x = x.root_mean_square_normalization
    @layers.each_with_index do |layer, layer_index|
      # Multi head attention block
      x_residual = x
      x = x.root_mean_square_normalization
      q = layer.attn_wq * x
      k = layer.attn_wk * x
      v = layer.attn_wv * x

      keys[layer_index] << k
      values[layer_index] << v

      x_attention = @n_head.times.flat_map do |head|
        offset = head * @head_dim
        head_query = q.slice(offset, @head_dim)
        head_keys = keys[layer_index].map { |key| key.slice(offset, @head_dim) }
        head_values = values[layer_index].map { |value| value.slice(offset, @head_dim) }

        attention_logits = head_keys.map do |key|
          head_query.dot(key) / Math.sqrt(@head_dim)
        end

        attention_weights = softmax(attention_logits)

        Array.new(@head_dim) do |j|
          head_values.zip(attention_weights).sum { |value, weight| value[j] * weight }
        end
      end

      x = layer.attn_wo * Vector.new(x_attention)
      x += x_residual

      # MLP block
      x_residual = x
      x = layer.mlp_fc1 * x.root_mean_square_normalization
      x = x.relu
      x = layer.mlp_fc2 * x
      x += x_residual
    end

    @lm_head * x
  end

  def softmax(logits)
    max_val = logits.max_by(&:data).data
    exps = logits.map { |val| (val - max_val).exp }
    total = exps.sum
    exps.map { |exp| exp / total }
  end

  def loss(doc)
    tokens = [@tokenizer.bos] + doc.each_char.map do |ch|
      @tokenizer.uniq_chars.index(ch)
    end + [@tokenizer.bos]
    sequence_length = [block_size, tokens.length - 1].min

    # Build the computation graph all the way to the loss
    key = Array.new(n_layers) { [] }
    value = Array.new(n_layers) { [] }
    losses = []

    sequence_length.times do |pos_id|
      token_id = tokens[pos_id]
      target_id = tokens[pos_id + 1]
      logits = gpt(token_id, pos_id, key, value)
      probabilities = softmax(logits)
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
end

return unless $PROGRAM_NAME == __FILE__

docs = File.readlines(File.join(__dir__, '../input.txt'), chomp: true).shuffle
tokenizer = Tokenizer.new(docs.join)
model = Model.new(tokenizer: tokenizer)
model.train(docs)

# Inference
temperature = 0.9
puts "\n ---- inference (new, hallucinated names) ----"

20.times do |sample_idx|
  key = Array.new(model.n_layers) { [] }
  value = Array.new(model.n_layers) { [] }
  token_id = tokenizer.bos
  sample = []
  model.block_size.times do |pos_id|
    logits = model.gpt(token_id, pos_id, key, value)
    probabilities = model.softmax(logits.map { |logit| logit / temperature })
    random = model.random.rand
    token_id = probabilities.find_index do |p|
      (random -= p.data).negative?
    end || (probabilities.length - 1)

    break if token_id == tokenizer.bos

    sample << tokenizer.uniq_chars[token_id]
  end
  puts "Sample #{sample_idx + 1}: #{sample.join}"
end
