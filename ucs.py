from search_base import SearchProblem, SearchAlgorithm, Node, State
from util import PriorityQueue


#---------------- Busca com custo uniforme (Uniform-Cost Search - UCS) ---------------#
class UniformCostSearch(SearchAlgorithm):
    # Construtor
    def __init__(self):
        super().__init__()
        self.actions: list[str] = []         # Lista de ações para chegar ao estado objetivo
        self.states: list[State] = []        # Lista de estados para chegar ao estado objetivo
        self.path_cost: float = None         # Soma dos custos ao longo do caminho
        self.num_states_explored: int = 0    # Número de estados explorados

    def g(self, n: Node) -> float:
        return n.path_cost

    # Implementação da UCS com tabela de estados alcançados para evitar reexploração
    def solve(self, search_problem: SearchProblem) -> None:
        # re-inicializa as variáveis
        self.actions = []
        self.states = []
        self.path_cost = None
        self.num_states_explored = 0

        # Cria o nó inicial a partir do estado inicial do problema
        initial_state = search_problem.get_initial_state()
        initial_node = Node(initial_state)

        # Inicializa a fronteira e a tabela de estados alcançados
        frontier = PriorityQueue([initial_node], key=lambda n: self.g(n))
        reached: dict[State, Node] = {initial_node.state: initial_node}  # melhor nó por estado

        # Loop principal da busca UCS
        while not frontier.is_empty():
            node = frontier.pop()  # nó com menor custo g(n)
            self.num_states_explored += 1

            # Se o estado do nó atual é objetivo, reconstrói solução
            if search_problem.is_goal(node.state):
                self.actions = node.path_actions()
                self.states = node.path_states()
                self.path_cost = node.path_cost
                return

            # Expande o nó atual
            for state, action, cost in search_problem.successors(node.state):
                child = Node(
                    state=state,
                    parent=node,
                    action=action,
                    path_cost=node.path_cost + cost
                )
                s = child.state

                # Só mantém se for a primeira vez ou se achou caminho mais barato
                if s not in reached or child.path_cost < reached[s].path_cost:
                    reached[s] = child
                    frontier.push(child)

        # Se não houver solução
        self.actions = []
        self.states = []
        self.path_cost = None