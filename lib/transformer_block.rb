require_relative 'matrix'

class TransformerBlock
  def initialize(n_embed:, n_head:, random:)
    @n_head = n_head
    @head_dim = n_embed / n_head

    @attn_wq = Matrix.random(n_embed, n_embed, random:)
    @attn_wk = Matrix.random(n_embed, n_embed, random:)
    @attn_wv = Matrix.random(n_embed, n_embed, random:)
    @attn_wo = Matrix.random(n_embed, n_embed, random:)
    @mlp_fc1 = Matrix.random(4 * n_embed, n_embed, random:)
    @mlp_fc2 = Matrix.random(n_embed, 4 * n_embed, random:)
  end

  def params
    [@attn_wq, @attn_wk, @attn_wv, @attn_wo,
     @mlp_fc1, @mlp_fc2].flat_map(&:params)
  end

  def forward(x, cache)
    x_residual = x
    x = x.root_mean_square_normalization
    q = @attn_wq * x
    k = @attn_wk * x
    v = @attn_wv * x

    cache.append(k, v)

    x_attention = @n_head.times.flat_map do |head|
      offset = head * @head_dim
      head_query = q.slice(offset, @head_dim)
      head_keys = cache.keys.map { |key| key.slice(offset, @head_dim) }
      head_values = cache.values.map { |value| value.slice(offset, @head_dim) }

      attention_logits = head_keys.map do |key|
        head_query.dot(key) / Math.sqrt(@head_dim)
      end

      attention_weights = Vector.new(attention_logits).softmax

      Array.new(@head_dim) do |j|
        head_values.zip(attention_weights).sum { |value, weight| value[j] * weight }
      end
    end

    x = @attn_wo * Vector.new(x_attention)
    x += x_residual

    # MLP block
    x_residual = x
    x = @mlp_fc1 * x.root_mean_square_normalization
    x = x.relu
    x = @mlp_fc2 * x
    x += x_residual
  end
end
