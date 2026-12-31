EPSILON_ADAM = 1e-8

class Adam
  def initialize(params, beta1: 0.85, beta2: 0.99)
    @params = params
    @beta1 = beta1
    @beta2 = beta2

    @first_moments = Array.new(params.length, 0.0)
    @second_moments = Array.new(params.length, 0.0)
    @step = 0
  end

  def step(learning_rate:)
    @step += 1
    # update the model parameters based on the corresponding gradients
    @params.each_with_index do |param, i|
      @first_moments[i] = moving_average(@first_moments[i], param.grad, @beta1)
      @second_moments[i] =
        moving_average(@second_moments[i], param.grad**2, @beta2)

      corrected_first_moment = bias_correct(@first_moments[i], @beta1, @step)
      corrected_second_moment = bias_correct(@second_moments[i], @beta2, @step)

      param.data -= learning_rate * corrected_first_moment / (Math.sqrt(corrected_second_moment) + EPSILON_ADAM)
      param.grad = 0
    end
  end

  private

  def moving_average(previous, observation, beta)
    (beta * previous) + ((1 - beta) * observation)
  end

  def bias_correct(moment, beta, step)
    moment / (1 - (beta**step))
  end
end
