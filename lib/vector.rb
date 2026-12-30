class Vector
  include Enumerable

  def initialize(elements)
    unless elements.is_a?(Array) && elements.all?(Value)
      raise ArgumentError, 'Vector elements must be Value objects'
    end

    @elements = elements
  end

  def each(&)
    @elements.each(&)
  end

  def +(other)
    raise ArgumentError, 'Vector size mismatch' unless size == other.size

    Vector.new(zip(other).map { |a, b| a + b })
  end

  def *(other)
    Vector.new(map { |element| element * other })
  end

  def dot(other)
    raise ArgumentError, 'Vector size mismatch' unless size == other.size

    zip(other).sum { |a, b| a * b }
  end

  def relu
    Vector.new(map(&:relu))
  end

  def slice(offset, length)
    Vector.new(@elements.slice(offset, length))
  end

  def size
    @elements.size
  end

  def [](index)
    @elements[index]
  end

  def softmax
    max_val = max_by(&:data).data
    exps = map { |val| (val - max_val).exp }
    total = exps.sum

    Vector.new(exps.map { |exp| exp / total })
  end

  def root_mean_square_normalization
    mean_square = sum { |value| value**2 } / size
    scale = (mean_square + 1e-5)**-0.5

    self * scale
  end
end
