from __future__ import annotations

from app.evaluation.domain import SCORE_MIN, JudgeScore
from app.evaluation.interfaces import CompletionProtocol, ModelT
from app.evaluation.metrics import tokenize
from app.evaluation.verdicts import CorrectnessVerdict, GroundednessVerdict

GROUNDEDNESS_SYSTEM_PROMPT: str = (
    "Ты — проверяющий, который сверяет ответ игрового терминала ТОЛЬКО с выдержками "
    "из архива. Эталона у тебя нет: сравнивать ответ можно только с выдержками.\n\n"
    "Оцени опору ответа на архив целым числом от 1 до 5:\n"
    "- 5 — каждое фактическое утверждение ответа есть в выдержках или прямо из них "
    "следует;\n"
    "- 3 — основное подкреплено, но часть деталей в выдержках не встречается;\n"
    "- 1 — ответ выдумывает механику, числа или детали, которых в выдержках нет.\n\n"
    "Если в выдержках нет ответа на вопрос, а терминал честно говорит, что сведений "
    "нет, — это 5: отказ ничего не выдумывает. Стиль, ругань и пересказ своими "
    "словами ошибкой не считаются.\n\n"
    "Снижая балл, приведи в comment точную цитату из ответа и объясни, чего не "
    "хватает в выдержках. Если цитаты, за которую снижается балл, в ответе нет — "
    "снижать балл нельзя.\n\n"
    "on_topic — сторож, а не оценка: false только тогда, когда ответ ушёл в другую "
    "тему. Честное «в архиве об этом ничего нет» остаётся on_topic=true.\n\n"
    "Ответ — один объект с полями groundedness (целое от 1 до 5), on_topic и comment."
)

CORRECTNESS_SYSTEM_PROMPT: str = (
    "Ты сверяешь ответ игрового терминала с эталонным ответом. Оценивай ТОЛЬКО "
    "ответ терминала: эталон — справка, его не оценивают и с ним не спорят.\n\n"
    "Оцени корректность целым числом от 1 до 5:\n"
    "- 5 — ответ верен и совпадает с эталоном по смыслу;\n"
    "- 3 — часть эталона передана верно, но что-то важное потеряно или искажено;\n"
    "- 1 — ответ противоречит эталону или отвечает не на тот вопрос.\n\n"
    "Терминал отвечает в образе персонажа: пересказ своими словами, ругань, шутки и "
    "стиль ошибкой не считаются — считается только смысл. Если ответ добавляет "
    "что-то, чего в эталоне нет, но не противоречит ему, это не повод снижать балл.\n\n"
    "Снижая балл, приведи в comment точную цитату из ответа. Если цитаты, за которую "
    "снижается балл, в ответе нет — снижать балл нельзя. Не приписывай ответу того, "
    "чего в нём не написано.\n\n"
    "Ответ — один объект с полями correctness (целое от 1 до 5) и comment."
)


class LLMJudge:
    """Оценивает ответ двумя независимыми судейскими запросами.

    Опора на архив и корректность относительно эталона разделены намеренно. Один
    запрос с обоими материалами смешивает два разных вопроса — «не выдумано ли
    это» и «верно ли это» — и слабая модель начинает оценивать эталон вместо
    ответа. Разные запросы видят разные материалы, поэтому спутать их нечем.

    Оба запроса идут со схемой вердикта: провайдер ограничен ею на генерации, а
    ``Pydantic`` проверяет результат. Разбирать ответ регексом больше не нужно —
    и нечем ошибиться, если модель окружит объект прозой или оборвёт его.
    """

    def __init__(self, model: CompletionProtocol, *, max_tokens: int | None = None) -> None:
        self._model = model
        self._max_tokens = max_tokens

    async def evaluate(
        self,
        *,
        question: str,
        answer: str,
        reference: str = "",
        context: str = "",
    ) -> JudgeScore:
        """Спросить у модели оба балла и собрать вердикт.

        Ответ без единого слова не отдаётся модели вовсе: слабый судья тогда
        оценивает справку, лежащую рядом, и выставляет высокие баллы ни за что.
        Низшая оценка здесь — не мнение модели, а факт, который не нужно у неё
        спрашивать. Корректность без эталона не оценивается совсем: сверять не с
        чем, и выдуманный балл испортил бы среднее.
        """
        if not tokenize(answer):
            return _empty_answer_score(has_reference=bool(reference.strip()))

        groundedness = await self._ask(
            GROUNDEDNESS_SYSTEM_PROMPT,
            self._build_groundedness_request(question=question, answer=answer, context=context),
            GroundednessVerdict,
        )

        if not reference.strip():
            return JudgeScore(
                correctness=None,
                groundedness=groundedness.groundedness,
                on_topic=groundedness.on_topic,
                groundedness_comment=groundedness.comment.strip(),
            )

        correctness = await self._ask(
            CORRECTNESS_SYSTEM_PROMPT,
            self._build_correctness_request(
                question=question, answer=answer, reference=reference
            ),
            CorrectnessVerdict,
        )
        return JudgeScore(
            correctness=correctness.correctness,
            groundedness=groundedness.groundedness,
            on_topic=groundedness.on_topic,
            correctness_comment=correctness.comment.strip(),
            groundedness_comment=groundedness.comment.strip(),
        )

    @staticmethod
    def _build_groundedness_request(*, question: str, answer: str, context: str) -> str:
        """Собрать текст задания для проверки опоры на архив.

        Эталона здесь нет и быть не должно: иначе ответ сверяется не с тем, на
        чём он построен, и выдуманный факт проходит, когда эталон молчит.
        """
        return "\n\n".join(
            (
                f"Вопрос игрока:\n{question}",
                f"Выдержки из архива (единственная опора для проверки):\n{context or '(пусто)'}",
                f"Ответ терминала (оценивай только его):\n{answer}",
            )
        )

    @staticmethod
    def _build_correctness_request(*, question: str, answer: str, reference: str) -> str:
        """Собрать текст задания для сверки с эталоном.

        Оцениваемый ответ идёт последним и отделён от справки: слабая модель
        склонна оценивать то, что лежит рядом с вопросом, и когда ответ шёл первым,
        она нередко оценивала эталон вместо него.
        """
        return "\n\n".join(
            (
                f"Вопрос игрока:\n{question}",
                f"Эталонный ответ (справка, не оценивать):\n{reference}",
                f"Ответ терминала (оценивай только его):\n{answer}",
            )
        )

    async def _ask(
        self,
        system_prompt: str,
        request: str,
        schema: type[ModelT],
    ) -> ModelT:
        """Отправить задание модели и получить вердикт, проверенный схемой."""
        return await self._model.complete_structured(
            system_prompt,
            request,
            schema,
            temperature=0.0,
            max_tokens=self._max_tokens,
        )


def _empty_answer_score(*, has_reference: bool) -> JudgeScore:
    """Баллы пустого ответа: спрашивать тут нечего, и вопрос не в качестве текста."""
    return JudgeScore(
        correctness=SCORE_MIN if has_reference else None,
        groundedness=SCORE_MIN,
        on_topic=False,
        correctness_comment="Ответ терминала пуст: сверять нечего.",
        groundedness_comment="Ответ терминала пуст: судья не оценивает пустоту.",
    )
