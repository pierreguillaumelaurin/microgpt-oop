class KVCache
  attr_reader :keys, :values

  def initialize
    @keys = []
    @values = []
  end

  def append(key, value)
    @keys << key
    @values << value
  end
end
