require 'minitest/autorun'
require_relative '../lib/microgpt'

class MicroGPTTest < Minitest::Test
  # Reference values from the original MicroGPT using this small model.
  def setup
    @tokenizer = Tokenizer.new('emma')
    @model = Model.new(tokenizer: @tokenizer, random: Random.new(42),
                       n_embed: 4, n_head: 2, block_size: 5)
  end

  def test_forward_pass_produces_expected_logits
    caches =
      Array.new(@model.n_layers) { KVCache.new }
    # Predict the next character after BOS, e, m.
    @model.forward(@tokenizer.bos, 0, caches)
    @model.forward(0, 1, caches)
    logits = @model.forward(1, 2, caches)

    expected = [0.2531026825, -0.1206793155, -0.3698289156, -0.0960633534]
    assert_close expected, logits.map(&:data)
  end

  def test_backward_pass_computes_expected_gradients
    @model.loss('emma').backward

    expected = [0.6143668044, 0.6090923313, 0.2695432323,
                -0.0000108351, 0.0000258907, 0.0028116380, -0.0023426466,
                0.0058848949, 0.0036751302]
    assert_close expected, sample_weights.map(&:grad)
  end

  def test_training_step_produces_expected_loss_and_weights
    loss = @model.train(['emma'], steps: 1)

    assert_in_delta 1.3561334032, loss, 1e-8
    expected = [0.0254493116, -0.0206145083, -0.0973918772,
                0.0758240573, -0.0180371407, -0.0524975225, 0.0776445111,
                -0.0551399588, -0.0488024102]
    assert_close expected, sample_weights.map(&:data)
  end

  def test_training_step_resets_gradients
    @model.train(['emma'], steps: 1)

    assert(@model.params.all? { |param| param.grad.zero? })
  end

  private

  def sample_weights
    # One weight each from token and position embeddings, LM head, Q/K/V/O and FC1/FC2.
    @model.params.values_at(6, 30, 48, 56, 79, 97, 109, 171, 227)
  end

  def assert_close(expected, actual)
    assert_equal expected.size, actual.size
    expected.each_with_index { |value, i| assert_in_delta value, actual[i], 1e-8, "index #{i}" }
  end
end
