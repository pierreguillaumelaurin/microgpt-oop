class Matrix
  include Enumerable

  def initialize(rows)
    unless rows.all? { |row| row.size == rows.first.size }
      raise ArgumentError, 'Matrix rows must have equal dimensions'
    end

    unless rows.is_a?(Array) && rows.all?(Vector)
      raise ArgumentError, 'Matrix rows must be Vector objects'
    end

    @rows = rows
  end

  def each(&)
    @rows.each(&)
  end

  def self.random(rows, columns, random:, standard_deviation: 0.08)
    vectors = Array.new(rows) do
      Vector.new(
        Array.new(columns) { Value.new(gaussian(random:, standard_deviation:)) }
      )
    end

    new(vectors)
  end

  def [](index)
    @rows[index]
  end

  def *(other)
    Vector.new(map { |row| row.dot(other) })
  end

  def params
    flat_map(&:to_a)
  end

  def self.gaussian(random:, mean: 0.0, standard_deviation: 1.0)
    u1 = 1.0 - random.rand
    u2 = random.rand

    standard_normal = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math::PI * u2)

    mean + (standard_deviation * standard_normal)
  end

  private_class_method :gaussian
end
