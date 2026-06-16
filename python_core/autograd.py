import math

class Value:
    __slots__ = ('data', 'grad', '_children', '_local_grads')
    def __init__(self, data, children=(), local_grads=()):
        self.data = data
        self.grad = 0
        self._children = children
        self._local_grads = local_grads

    def __add__(self, o): 
        o = o if isinstance(o, Value) else Value(o)
        return Value(self.data + o.data, (self, o), (1, 1))
    
    def __radd__(self, o): return self + o
    
    def __mul__(self, o): 
        o = o if isinstance(o, Value) else Value(o)
        return Value(self.data * o.data, (self, o), (o.data, self.data))
    
    def __rmul__(self, o): return self * o
    
    def __sub__(self, o): return self + (-o)
    
    def __rsub__(self, o): return o + (-self)
    
    def __truediv__(self, o): return self * o**-1
    
    def __rtruediv__(self, o): return o * self**-1
    
    def __pow__(self, o): 
        return Value(self.data**o, (self,), (o * self.data**(o-1),))
    
    def exp(self): 
        return Value(math.exp(self.data), (self,), (math.exp(self.data),))
    
    def log(self): 
        return Value(math.log(self.data), (self,), (1/self.data,))
    
    def __neg__(self): 
        return self * -1
    
    def relu(self): 
        return Value(max(0.0, self.data), (self,), (float(self.data > 0),))

    def backward(self):
        topo, visited = [], set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for c in v._children: build(c)
                topo.append(v)
        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            for c, lg in zip(v._children, v._local_grads): 
                c.grad += lg * v.grad
