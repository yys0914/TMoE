import threading
import queue

event_Func_Eval = threading.Event()
event_Eval_Model= threading.Event()
event_Eval_Func= threading.Event()
event_Model_Eval= threading.Event()


queue_Func_Eval= queue.Queue()
queue_Eval_Model= queue.Queue()
queue_Eval_Func= queue.Queue()


