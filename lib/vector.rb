class Vector
  include Enumerable

  def initialize(elements)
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

  def slice(offset, length)
    Vector.new(@elements.slice(offset, length))
  end

  def size
    @elements.size
  end

  def [](index)
    @elements[index]
  end
end
