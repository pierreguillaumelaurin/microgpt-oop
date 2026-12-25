class Value
  attr_reader :children, :local_grads
  attr_accessor :grad, :data

  def initialize(data, children = [], local_grads = [])
    @data = data
    @grad = 0
    @children = children
    @local_grads = local_grads
  end

  def +(other)
    other = Value.new(other) unless other.is_a?(Value)
    Value.new(@data + other.data, [self, other], [1, 1])
  end

  def *(other)
    other = Value.new(other) unless other.is_a?(Value)
    Value.new(@data * other.data, [self, other], [other.data, @data])
  end

  def -(other)
    self + (other * -1)
  end

  def /(other)
    self * (other**-1)
  end

  def **(other)
    Value.new(@data**other, [self], [other * (@data**(other - 1))])
  end

  def log
    Value.new(Math.log(@data), [self], [1 / @data])
  end

  def exp
    Value.new(Math.exp(@data), [self], [Math.exp(@data)])
  end

  def relu
    Value.new([0, @data].max, [self], [@data.positive? ? 1.0 : 0.0])
  end

  def coerce(other)
    [Value.new(other), self]
  end

  def backward
    topo = []
    visited = Set.new
    topological_order = lambda do |value|
      next unless visited.add?(value)

      value.children.each { |child| topological_order.call(child) }
      topo << value
    end

    topological_order.call(self)
    @grad = 1

    topo.reverse_each do |value|
      value.children.zip(value.local_grads) do |child, local_grad|
        child.grad += local_grad * value.grad
      end
    end
  end

  def inspect
    "Value(data=#{@data}, grad=#{grad})"
  end
end
