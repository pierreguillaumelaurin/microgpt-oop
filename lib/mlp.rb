require_relative 'matrix'

class MLP
  def initialize(n_embed:, random:)
    @up_projection = Matrix.random(4 * n_embed, n_embed, random:)
    @down_projection = Matrix.random(n_embed, 4 * n_embed, random:)
  end

  def params
    [@up_projection, @down_projection].flat_map(&:params)
  end

  def forward(x)
    hidden_activations = (@up_projection * x).relu

    @down_projection * hidden_activations
  end
end
