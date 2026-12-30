require_relative 'matrix'
require_relative 'mlp'
require_relative 'multi_head_attention'

class TransformerBlock
  def initialize(n_embed:, n_head:, random:)
    @attention = MultiHeadAttention.new(n_embed:, n_head:, random:)
    @mlp = MLP.new(n_embed:, random:)
  end

  def params
    [@attention, @mlp].flat_map(&:params)
  end

  def forward(x, cache)
    x += @attention.forward(x.root_mean_square_normalization, cache)
    x + @mlp.forward(x.root_mean_square_normalization)
  end
end
