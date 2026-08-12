from app.config.settings import settings


class CurrentLegalValues:

    def minimum_wage_answer(self, question: str, language: str) -> str | None:
        value = (question or "").casefold()

        keywords = (
            "minimum wage",
            "minimum əməkhaqq",
            "minimum maas",
            "minimum maaş",
            "10 misli",
            "ten times",
            "asgari ücret",
            "asgari ucret",
            "минимальн",
        )

        if not any(keyword in value for keyword in keywords):
            return None

        wage = settings.current_minimum_wage_azn
        effective_from = settings.current_minimum_wage_effective_from

        if wage is None:
            return None

        required_income = wage * 10
        date_text = effective_from or "the configured effective date"

        answers = {
            "az": (
                f"Cari minimum əməkhaqqı {wage} AZN-dir "
                f"(qüvvəyə minmə tarixi: {date_text}). "
                f"Bu proqram üzrə standart gəlir həddi onun 10 mislidir: "
                f"{required_income} AZN aylıq."
            ),
            "en": (
                f"The configured current minimum wage is {wage} AZN "
                f"(effective from {date_text}). "
                f"For this programme, the standard income threshold is ten times "
                f"that amount: {required_income} AZN per month."
            ),
            "tr": (
                f"Yapılandırılmış güncel asgari ücret {wage} AZN'dir "
                f"(yürürlük tarihi: {date_text}). "
                f"Bu program için standart gelir eşiği bunun on katıdır: "
                f"aylık {required_income} AZN."
            ),
            "ru": (
                f"Настроенный текущий минимальный размер оплаты труда составляет "
                f"{wage} AZN (дата вступления в силу: {date_text}). "
                f"Стандартный порог дохода по программе — десятикратный размер: "
                f"{required_income} AZN в месяц."
            ),
        }

        return answers.get(language, answers["en"])