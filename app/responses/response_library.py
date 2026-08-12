class ResponseLibrary:

    RESPONSES = {
        "az": {
            "greeting": (
                "Salam! Azərbaycanın Yüksəkixtisaslı Miqrant Proqramı barədə sizə "
                "necə kömək edə bilərəm?"
            ),
            "thanks": (
                "Siz sağ olun. Başqa sualınızı verə bilərsiniz."
            ),
            "goodbye": (
                "Sağ olun. Sizə uğurlar arzulayıram."
            ),
            "small_talk": (
                "Təşəkkür edirəm, hər şey qaydasındadır. "
                "Yüksəkixtisaslı Miqrant Proqramı ilə bağlı sualınızı verə bilərsiniz."
            ),
            "clarification": (
                "Nəyi nəzərdə tutduğunuzu dəqiqləşdirə bilərsiniz? Məsələn, müraciət, "
                "qiymətləndirmə, elektron sənəd və ya proqram qalibindən sonrakı addımlar barədə soruşa bilərsiniz."
            ),
            "identity": (
                "Mən Azərbaycanın Yüksəkixtisaslı Miqrant Proqramı üzrə "
                "məlumat verən köməkçiyəm. Proqramın meyarları, müraciət qaydası, "
                "sənədləri və qaliblər üçün imtiyazları barədə cavab verə bilərəm."
            ),
            "harmful": (
                "Bu mövzuda kömək edə bilmərəm."
            ),
            "no_information": (
                "Təəssüf ki, mövcud rəsmi miqrasiya məlumatlarında "
                "bu suala etibarlı cavab tapa bilmədim."
            ),
            "security": (
                "Bu sorğunu təhlükəsizlik səbəbindən emal edə bilmirəm."
            ),
            "service_unavailable": (
                "Xidmət hazırda müvəqqəti olaraq əlçatan deyil. "
                "Zəhmət olmasa bir qədər sonra yenidən cəhd edin."
            ),
        },
        "ru": {
            "greeting": (
                "Здравствуйте! Чем могу помочь по вопросам Программы "
                "высококвалифицированных мигрантов Азербайджана?"
            ),
            "thanks": (
                "Пожалуйста. Можете задать следующий вопрос."
            ),
            "goodbye": (
                "Всего доброго."
            ),
            "small_talk": (
                "Спасибо, всё в порядке. Можете задать вопрос "
                "по миграционным вопросам."
            ),
            "clarification": (
                "Пожалуйста, уточните, что вы имеете в виду. Например, можно спросить о подаче заявления, "
                "оценке, электронном документе или действиях после одобрения."
            ),
            "identity": (
                "Я — информационный помощник по Программе "
                "высококвалифицированных мигрантов Азербайджана. "
                "Я отвечаю о критериях, процедуре подачи, документах и льготах программы."
            ),
            "harmful": (
                "Я не могу помочь с этим."
            ),
            "no_information": (
                "К сожалению, в доступных официальных миграционных "
                "материалах не удалось найти надёжный ответ "
                "на этот вопрос."
            ),
            "security": (
                "Я не могу обработать этот запрос "
                "по соображениям безопасности."
            ),
            "service_unavailable": (
                "Сервис временно недоступен. "
                "Пожалуйста, попробуйте позже."
            ),
        },
        "en": {
            "greeting": (
                "Hello! How can I help with Azerbaijan's Highly Skilled Migrant Programme?"
            ),
            "thanks": (
                "You're welcome. You may ask another question."
            ),
            "goodbye": (
                "Goodbye."
            ),
            "small_talk": (
                "I'm functioning normally. You may ask a question "
                "about migration matters."
            ),
            "clarification": (
                "Could you clarify what you mean? For example, you can ask about applying, "
                "the assessment, the electronic document, or the steps after approval."
            ),
            "identity": (
                "I am the Azerbaijan Highly Skilled Migrant Programme Assistant. "
                "I can help with the programme's criteria, application procedure, documents and benefits."
            ),
            "harmful": (
                "I cannot help with that."
            ),
            "no_information": (
                "Unfortunately, I could not find a reliable answer "
                "in the available official migration information."
            ),
            "security": (
                "I cannot process this request for security reasons."
            ),
            "service_unavailable": (
                "The service is temporarily unavailable. "
                "Please try again later."
            ),
        },
        "tr": {
            "greeting": (
                "Merhaba! Azerbaycan Yüksek Nitelikli Göçmen Programı hakkında "
                "size nasıl yardımcı olabilirim?"
            ),
            "thanks": "Rica ederim. Başka bir soru sorabilirsiniz.",
            "goodbye": "Hoşça kalın.",
            "small_talk": (
                "Teşekkür ederim, her şey yolunda. Yüksek Nitelikli Göçmen "
                "Programı hakkında sorunuzu sorabilirsiniz."
            ),
            "clarification": (
                "Ne demek istediğinizi açıklayabilir misiniz? Örneğin başvuru, değerlendirme, "
                "elektronik belge veya onaydan sonraki adımlar hakkında sorabilirsiniz."
            ),
            "identity": (
                "Ben Azerbaycan Yüksek Nitelikli Göçmen Programı bilgi asistanıyım. "
                "Programın kriterleri, başvuru süreci, belgeleri ve avantajları hakkında yardımcı olabilirim."
            ),
            "harmful": "Bu konuda yardımcı olamam.",
            "no_information": (
                "Ne yazık ki mevcut resmî göç kaynaklarında bu soruya güvenilir bir cevap bulamadım."
            ),
            "security": "Güvenlik nedeniyle bu isteği işleyemiyorum.",
            "service_unavailable": (
                "Hizmet şu anda geçici olarak kullanılamıyor. Lütfen daha sonra tekrar deneyin."
            ),
        },
    }

    @classmethod
    def get(
        cls,
        language: str,
        response_type: str,
    ) -> str:

        selected_language = (
            language
            if language in cls.RESPONSES
            else "az"
        )

        return cls.RESPONSES[
            selected_language
        ][response_type]

    @classmethod
    def greeting(cls, language: str) -> str:
        return cls.get(language, "greeting")

    @classmethod
    def thanks(cls, language: str) -> str:
        return cls.get(language, "thanks")

    @classmethod
    def goodbye(cls, language: str) -> str:
        return cls.get(language, "goodbye")

    @classmethod
    def small_talk(cls, language: str) -> str:
        return cls.get(language, "small_talk")

    @classmethod
    def clarification(cls, language: str) -> str:
        return cls.get(language, "clarification")

    @classmethod
    def identity(cls, language: str) -> str:
        return cls.get(language, "identity")

    @classmethod
    def harmful(cls, language: str) -> str:
        return cls.get(language, "harmful")

    @classmethod
    def no_information(cls, language: str) -> str:
        return cls.get(language, "no_information")

    @classmethod
    def security(cls, language: str) -> str:
        return cls.get(language, "security")

    @classmethod
    def service_unavailable(cls, language: str) -> str:
        return cls.get(language, "service_unavailable")

    @classmethod
    def no_information_with_contact(cls, language: str) -> str:
        contacts = {
            "az": (
                "Dəqiq məlumat üçün Dövlət Miqrasiya Xidməti ilə əlaqə saxlamağınız tövsiyə olunur:\n"
                "E-poçt: info@pass.gov.az\nÇağrı mərkəzi: (012) 919\n"
                "Xaricdən zənglər: (+994 12) 565 61 17\n"
                "Ünvan: AZ1114, Bakı şəhəri, Binəqədi rayonu, 3123-cü məhəllə"
            ),
            "en": (
                "For an authoritative clarification, please contact the State Migration Service:\n"
                "Email: info@pass.gov.az\nCall Center: (012) 919\n"
                "International calls: (+994 12) 565 61 17\n"
                "Address: AZ1114, 3123 Block, Binagadi district, Baku city"
            ),
            "ru": (
                "Для официального уточнения рекомендуется обратиться в Государственную миграционную службу:\n"
                "Эл. почта: info@pass.gov.az\nКолл-центр: (012) 919\n"
                "Звонки из-за рубежа: (+994 12) 565 61 17\n"
                "Адрес: AZ1114, город Баку, Бинагадинский район, квартал 3123"
            ),
            "tr": (
                "Resmî açıklama için Devlet Göç Hizmeti ile iletişime geçmeniz önerilir:\n"
                "E-posta: info@pass.gov.az\nÇağrı Merkezi: (012) 919\n"
                "Yurt dışından aramalar: (+994 12) 565 61 17\n"
                "Adres: AZ1114, Bakü, Binagadi ilçesi, 3123 Blok"
            ),
        }
        selected = language if language in contacts else "az"
        return f"{cls.no_information(selected)}\n\n{contacts[selected]}"
