import aio_pika
from aio_pika.abc import AbstractChannel

COMMANDS_EXCHANGE = "rag.commands"
QUERY_QUEUE = "rag.queries"
QUERY_ROUTING_KEY = "rag.query.requested"
DEAD_LETTER_EXCHANGE = "rag.dlx"
DEAD_QUEUE = "rag.dead"
DEAD_ROUTING_KEY = "rag.dead"


async def declare_topology(channel: AbstractChannel) -> None:
    """Объявить durable-обменники, очереди и привязки для команд RAG."""

    dead_exchange = await channel.declare_exchange(
        DEAD_LETTER_EXCHANGE,
        aio_pika.ExchangeType.DIRECT,
        durable=True,
    )
    dead_queue = await channel.declare_queue(DEAD_QUEUE, durable=True)
    await dead_queue.bind(dead_exchange, routing_key=DEAD_ROUTING_KEY)

    commands_exchange = await channel.declare_exchange(
        COMMANDS_EXCHANGE,
        aio_pika.ExchangeType.DIRECT,
        durable=True,
    )
    queries_queue = await channel.declare_queue(
        QUERY_QUEUE,
        durable=True,
        arguments={
            "x-dead-letter-exchange": DEAD_LETTER_EXCHANGE,
            "x-dead-letter-routing-key": DEAD_ROUTING_KEY,
        },
    )
    await queries_queue.bind(commands_exchange, routing_key=QUERY_ROUTING_KEY)
