from search_base import SearchProblem, SearchAlgorithm, Node, State
from util import PriorityQueue

#---------------- Busca A* (A-Star Search) ---------------#
class AStar(SearchAlgorithm):
    # Construtor
    def __init__(self):
        super().__init__()
        self.actions: list[str] = []           # Lista de ações para chegar ao estado objetivo
        self.states: list[State] = []          # Lista de estados para chegar ao estado objetivo
        self.path_cost: float = None           # Soma dos custos ao longo do caminho
        self.num_states_explored: int = 0      # Número de estados explorados
         
    def solve(self, search_problem: SearchProblem) -> None:
        # re-inicializa as variáveis
        self.actions = []
        self.states = []
        self.path_cost = None
        self.num_states_explored = 0

        # Cria o nó inicial a partir do estado inicial do problema
        initial_state = search_problem.get_initial_state()
        initial_node = Node(initial_state)

        # Fronteira ordenada por f(n) = g(n) + h(n)
        frontier = PriorityQueue(
            [initial_node],
            key=lambda n: n.path_cost + search_problem.h(n.state)
        )
        reached: dict[State, Node] = {initial_node.state: initial_node}

        # Loop principal da busca A*
        while not frontier.is_empty():
            node = frontier.pop()  # nó com menor f(n)
            self.num_states_explored += 1

            # Teste de objetivo
            if search_problem.is_goal(node.state):
                self.actions = node.path_actions()
                self.states = node.path_states()
                self.path_cost = node.path_cost
                return

            # Expande o nó atual
            for state, action, cost in search_problem.successors(node.state):
                child = Node(state=state,
                             parent=node,
                             action=action,
                             path_cost=node.path_cost + cost)
                s = child.state

                # Critério de atualização (igual UCS): melhor caminho até s
                if s not in reached or child.path_cost < reached[s].path_cost:
                    reached[s] = child
                    frontier.push(child)

        # Se não encontrar solução
        self.actions = []
        self.states = []
        self.path_cost = None