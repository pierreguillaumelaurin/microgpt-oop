require_relative 'matrix'

class MultiHeadAttention
  def initialize(n_embed:, n_head:, random:)
    @n_head = n_head
    @head_dim = n_embed / n_head

    @query_projection = Matrix.random(n_embed, n_embed, random:)
    @key_projection = Matrix.random(n_embed, n_embed, random:)
    @value_projection = Matrix.random(n_embed, n_embed, random:)
    @output_projection = Matrix.random(n_embed, n_embed, random:)
  end

  def params
    [@query_projection, @key_projection, @value_projection, @output_projection].flat_map(&:params)
  end

  def forward(x, cache)
    q = @query_projection * x
    k = @key_projection * x
    v = @value_projection * x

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

    @output_projection * Vector.new(x_attention)
  end
end
