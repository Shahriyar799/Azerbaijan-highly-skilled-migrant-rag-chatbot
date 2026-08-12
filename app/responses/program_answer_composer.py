"""Deterministic answers for the highly skilled migrant programme corpus.

These answers are deliberately source-gated.  They are used for the common
questions where the four programme documents contain a complete, unambiguous
rule; all other questions continue through the grounded LLM path.
"""
from __future__ import annotations

import re

from langchain_core.documents import Document


class ProgramAnswerComposer:
    """Compose short Azerbaijani answers from retrieved programme pages."""

    _PROGRAM_NAMES = ("meyarlar", "qaydalar", "imtiyaz", "highly_skilled_migrant")

    def compose(self, query: str, documents: list[Document], language: str) -> str | None:
        if not documents or not self._is_program_corpus(documents):
            return None
        q = self._compact(query)
        evidence = "\n".join(document.page_content for document in documents)
        e = self._compact(evidence)
        if language == "en":
            return self._compose_english(q, e)
        if language != "az":
            return None

        # Audience questions are distinct from the definition of a winner.
        # Keep this branch explicit so "kimə şamil olunur?" does not fall
        # through to the LLM and accidentally inherit unrelated citations or
        # scoring details from the retrieved pages.
        audience_query = self._any(
            q,
            "kimə şamil",
            "kimlərə şamil",
            "kimə tətbiq",
            "kimlərə tətbiq",
            "proqram kimə",
            "proqram kimlərə",
            # A few clients/transports replace ə/ş with '?'; retain a narrow
            # fallback for the distinctive phrase "kim? ?amil olunur".
            "kim? ?amil olunur",
            "kim ?amil olunur",
            "kimlər üçündür",
            "kimlər üçün",
        )
        if audience_query and self._any(
            e,
            "proqram çərçivəsində müraciət edən əcnəbilərin",
            "vətəndaşlığı olmayan şəxslərin",
        ):
            return (
                "Proqram Azərbaycanda ödənişli əmək fəaliyyətinə cəlb olunmaq üçün müraciət edən "
                "əcnəbilərə və vətəndaşlığı olmayan şəxslərə şamil olunur."
            )

        definition_query = self._any(q, "kimdir", "kimlər üçündür", "kimlər üçündür", "kimlər üçün", "who") or (
            self._any(q, "nədir", "what is")
            and not self._any(q, "bal", "meyar", "keçid")
        )
        if definition_query and self._any(e, "yüksəkixtisaslı miqrant", "yüksəkixtisaslı miqrant hesab olunur"):
            return (
                "Yüksəkixtisaslı miqrant — bu proqram çərçivəsində müraciəti qiymətləndirilərək müsbət cavablandırılmış əcnəbi və ya "
                "vətəndaşlığı olmayan şəxsdir. Proqram həmin şəxslərin Azərbaycanda ödənişli əmək fəaliyyətinə cəlb edilməsini nəzərdə tutur. "
                "Qiymətləndirmədə keçid balı və aidiyyəti dövlət orqanlarının müsbət rəyi nəzərə alınır. "
                "(Qaydalar, bənd 3.5–3.6)"
            )

        if self._any(q, "proqram haqqında", "proqram barədə", "məlumat ver", "haqqında məlumat") and self._any(e, "ödənişli əmək fəaliyyəti", "qiymətləndirilməsi"):
            return (
                "Yüksəkixtisaslı Miqrant Proqramı əcnəbilərin və vətəndaşlığı olmayan şəxslərin Azərbaycanda ödənişli əmək fəaliyyətinə "
                "cəlb edilməsi üçün onların mütəxəssis olduqları sahə üzrə bilik və bacarıqlarının qiymətləndirilməsini nəzərdə tutur. "
                "Müraciət Portalda qəbul edilir, qiymətləndirmə meyarları üzrə bal verilir və ən azı 70 bal toplayan, həmçinin müsbət rəy alan şəxs "
                "yüksəkixtisaslı miqrant hesab olunur. (Qaydalar, bənd 1.1–1.4 və 3.1–3.6)"
            )

        if self._any(q, "proqram üçün ödəniş tələb olunur ?", "rüsum") and self._any(e, "pul ", "ödəniş"):
            return (
                "Yüksəkixtisaslı Miqrant Proqramı üçün müraciət etmək və qiymətləndirmə prosesində iştirak etmək tamamilə ödənişsizdir. "
            )


        if self._any(q, "meyar", "bal", "neçə bal", "keçid balı", "qiymətləndir", "uyğun", "şərt", "necə yüksək") and self._all(e, "55", "20", "15", "10") and "70" in e:
            return (
                "Yüksəkixtisaslı miqrant kimi qiymətləndirilmədə ümumilikdə ən azı 70 bal toplamaq tələb olunur. "
                "Qiymətləndirmə dörd meyar üzrə aparılır: ixtisas sahəsində təcrübə (0–55 bal), "
                "ölkənin sosial-iqtisadi inkişaf istiqamətləri ilə uyğunluq (0–20 bal), maliyyə təminatı (0–15 bal) "
                "və daxili əmək bazarına müsbət təsir (0–10 bal). (Qiymətləndirmə meyarları, bənd 2; bənd 3.1–3.6; Qaydalar, bənd 3.5)"
            )

        if self._any(q, "qüvvəyə minməsi", "qüvvəyə mindikdən", "apostil", "leqallaşdır", "1 il") and not self._any(q, "ləğv") and self._any(e, "3.8", "apostil", "leqallaşdır"):
            return (
                "Elektron sənədin qüvvəyə minməsi üçün sənədlər elektron sənəd əldə edildikdən sonra, Azərbaycana gəlməzdən əvvəl, "
                "lakin 1 ildən gec olmayaraq apostil və ya leqallaşdırılmış surətlərdə Portala daxil edilməlidir. Xidmət sənədlərə "
                "3 iş günü ərzində baxır. (Qaydalar, bənd 3.8)"
            )

        if self._any(q, "ləğv", "ləğv oluna", "qüvvəyə mindikdən sonra") and self._any(e, "4.2.1", "4.2.2", "elektron sənəd ləğv edilir"):
            return (
                "Bəli. Elektron sənəd, o cümlədən sənədlər 3.8-ci bənddəki müddətdə və tələblərə uyğun təqdim edilmədikdə, "
                "4.1-ci bənddə göstərilən hallar aşkar edildikdə, fəaliyyətə başladıqdan sonra gəlir və fəaliyyət tələbləri pozulduqda, "
                "ölkəyə vaxtında səfər edilmədikdə və ya şəxs sənədin ləğvi üçün özü müraciət etdikdə ləğv edilə bilər. "
                "(Qaydalar, bənd 4.2.1–4.2.7)"
            )

        if self._any(q, "nə qədər", "müddət", "neçə gün", "iş günü", "iÅŸ gÃ¼nÃ¼", "20", "baxıl", "processing") and self._all(e, "20", "iş günü"):
            return (
                "Müraciətə portalda qeydiyyata alındığı gündən 20 iş günü müddətində baxılır. "
                "Zəruri hallarda aidiyyəti dövlət orqanlarının rəyi alınır; həmin orqanlar rəyi 5 iş günü ərzində təqdim edir. "
                "Əlavə araşdırma tələb olunarsa, baxılma müddəti 10 iş günü uzadıla bilər. (Qaydalar, bənd 2.2 və 2.5)"
            )

        if self._any(q, "hara", "haraya", "portal", "kabinet", "apply") and self._all(e, "elektron kabinet", "portal"):
            return (
                "Müraciət “Yüksəkixtisaslı miqrant” portalında elektron kabinet vasitəsilə edilir. "
                "Ərizə elektron qaydada doldurulur və tələb olunan sənədlər ona əlavə olunur; portalda Azərbaycan, türk, "
                "ingilis və rus dillərindən istifadə etmək mümkündür. (Qaydalar, bənd 1.2 və 2.1)"
            )

        if self._any(q, "sənəd", "tələb olunur", "nə lazımdır", "documents") and self._any(e, "ərizə-anket", "sərhədkeçmə sənədi"):
            return (
                "Müraciət elektron ərizə-anketlə edilir və ona şəxsiyyəti təsdiq edən sərhədkeçmə sənədinin, "
                "eləcə də ərizədə göstərilən məlumatları təsdiq edən sənədlərin surətləri əlavə olunur. "
                "Sənədlər Azərbaycan, türk, ingilis və ya rus dillərində təqdim edilə bilər; digər dillərdə olan sənədlər "
                "tərcümə və təsdiq tələblərinə uyğun hazırlanmalıdır. (Qaydalar, bənd 2.1–2.4)"
            )

        if self._any(q, "etibarl", "qüvvədə", "neçə il", "valid") and self._all(e, "5 il", "elektron sənəd"):
            return "Yüksəkixtisaslı miqrant hesab olunmasını təsdiq edən elektron sənəd 5 il müddətində etibarlıdır. (Qaydalar, bənd 3.8–3.9)"

        if self._any(q, "imtina", "rədd", "nə vaxt", "səbəb") and self._any(e, "imtina", "4.1"):
            return (
                "Müraciətdən imtina əsasları Qaydaların 4.1-ci bəndində, elektron sənədin ləğvi əsasları isə 4.2-ci bəndində göstərilir. "
                "Konkret halı qiymətləndirmək üçün həmin bəndlərdəki faktların sizin vəziyyətinizə uyğunluğu yoxlanmalıdır. "
                "(Qaydalar, bənd 4.1 və 4.2)"
            )

        if self._any(q, "kim qalib", "qalib sayılır") and self._any(q, "güzəşt", "qüzəşt", "imtiyaz", "fayda") and self._any(e, "elektron sənəd", "sadələşdirilmiş viza"):
            return (
                "Ən azı 70 bal toplayan və aidiyyəti dövlət orqanlarının müsbət rəyi olan şəxsin müraciəti müsbət cavablandırılır və o, "
                "yüksəkixtisaslı miqrant hesab olunur. Proqram qalibləri sadələşdirilmiş viza prosedurundan, ixtisas sahəsində iş icazəsindən "
                "azadolmadan, 3 ilədək müvəqqəti yaşama icazəsindən və 2 il fasiləsiz müvəqqəti yaşayışdan sonra daimi yaşama üçün müraciət etmək "
                "imkanından yararlana bilər. (Qaydalar, bənd 3.5–3.6; Proqram imtiyazları)"
            )

        if (
            self._any(
                q,
                "qalib oldum",
                "qalibəm",
                "qalib old",
                "qalib olandan sonra",
                "qalib olduqdan sonra",
                "sonra nə",
                "nə etməli",
                "növbəti addım",
                "növbəti addımlar",
                "what should i do next",
                "next step",
            )
            and self._any(e, "elektron sənəd", "apostil")
        ):
            return (
                "Proqram qalibi elektron sənədi əldə etdikdən sonra onun qüvvəyə minməsi üçün sənədləri "
                "Azərbaycana gəlməzdən əvvəl, lakin 1 ildən gec olmayaraq apostil etdirməli və ya leqallaşdırmalı, "
                "surətlərini Portala daxil etməlidir. Xidmət sənədlərə 3 iş günü ərzində baxır. "
                "Azərbaycana ilk daxil olduqdan sonra 180 gün ərzində mütəxəssis olduğu sahə üzrə fəaliyyətə başlamalıdır. "
                "Fəaliyyətə başladıqdan sonra hər 180 gün üzrə orta aylıq gəlir minimum əməkhaqqının 10 mislindən az olmamalıdır; "
                "son 60 gündə gəlirlərin cəmi minimum əməkhaqqının 20 mislindən çox olduqda istisna tətbiq edilir. "
                "Hər 180 günlük müddət başa çatdıqdan sonra bu məlumat növbəti 3 iş günü ərzində elektron kabinetdən Xidmətə təqdim edilməlidir. "
                "Bu tələblərə əməl edilmədikdə elektron sənəd ləğv edilə bilər."
            )

        if self._any(q, "imtiyaz", "güzəşt", "güzəştlər", "qüzəşt", "qüzəştlər", "fayda", "üstünlük", "nə verir", "iş icazəsi", "viza", "benefit") and self._any(e, "sadələşdirilmiş viza", "iş icazəsi"):
            return (
    "Proqram qalibləri diplomatik nümayəndəliklər və konsulluqlar, həmçinin ASAN Visa vasitəsilə "
    "sadələşdirilmiş viza prosedurundan yararlana bilərlər. "
    "Qalib şəxsin mütəxəssis olduğu sahə üzrə işləməsi üçün iş icazəsi tələb olunmur və ona "
    "üç ilədək müvəqqəti yaşama icazəsi verilə bilər. "
    "Yüksəkixtisaslı miqrantlara 180 gün ərzində 90 gündən çox Azərbaycan Respublikasından "
    "kənarda qalma məhdudiyyəti tətbiq edilmir. "
    "Qalib şəxs iki il fasiləsiz müvəqqəti yaşadıqdan sonra daimi yaşama icazəsi üçün müraciət edə bilər. "
    "Bu müraciət zamanı minimum maliyyə təminatını təsdiq edən sənəd tələb olunmur və dövlət dili, "
    "hüquq və vəzifələr üzrə bilik yoxlanılmır. "
    "Qaliblərin ailə üzvləri üçün sürətləndirilmiş yaşama icazəsi proseduru tətbiq olunur. "
    "Qalib şəxsin həyat yoldaşı və 23 yaşınadək uşaqları iş icazəsini daha qısa müddətdə, "
    "əmək miqrasiyası kvotasına və yerli namizədlərlə bağlı məhdudiyyətlər tətbiq edilmədən ala bilərlər."
)

        if self._any(q, "ailə", "həyat yoldaşı", "uşaq", "valideyn", "family") and self._any(e, "ailə üzvləri", "23 yaş"):
            return (
                "Proqram qalibinin həyat yoldaşı, yetkinlik yaşına çatmayan uşaqları, əmək qabiliyyəti olmayan övladları və himayəsində olan valideynləri "
                "üçün də sənədləşmə imkanları nəzərdə tutulur. Həyat yoldaşı və 23 yaşına çatmamış uşaqlar üstünlüklü qaydada iş icazəsi ala bilər. "
                "(Proqram imtiyazları)"
            )
        return None

    def compose_programme_overview(self, documents: list[Document], language: str) -> str | None:
        """Return a reviewed general programme summary without unrelated detail."""
        if not documents or not self._is_program_corpus(documents):
            return None

        answers = {
            "az": (
                "Yüksəkixtisaslı Miqrant Proqramı əcnəbilərin və vətəndaşlığı olmayan şəxslərin Azərbaycanda haqqı ödənilən əmək fəaliyyətinə cəlb olunması "
                "imkanlarını genişləndirmək üçün nəzərdə tutulub. Müraciət “Yüksəkixtisaslı miqrant” portalında elektron kabinet vasitəsilə edilir. "
                "Ərizə-anket və onu təsdiq edən sənədlər Portala yüklənir. Qiymətləndirmə ixtisas üzrə təcrübə, ölkənin sosial-iqtisadi inkişaf istiqamətləri ilə uyğunluq, "
                "maliyyə təminatı və daxili əmək bazarına müsbət təsir meyarları əsasında aparılır. Keçid balı ən azı 70 baldır; bununla yanaşı aidiyyəti dövlət orqanlarının müsbət rəyi tələb olunur. "
                "Portalda qeydiyyata alınmış müraciətə adətən 20 iş günü ərzində baxılır və əlavə araşdırma zəruri olduqda müddət 10 iş gününədək uzadıla bilər. "
                "Müraciət müsbət cavablandırıldıqda şəxsin yüksəkixtisaslı miqrant hesab olunması elektron sənədlə rəsmiləşdirilir."
            ),
            "en": (
                "The Highly Skilled Migrant Programme is intended to expand opportunities for foreign nationals and stateless persons to engage in paid work in Azerbaijan. "
                "Applications are submitted through an electronic cabinet on the Highly Skilled Migrant Portal, together with the application form and supporting documents. "
                "Assessment covers professional experience, alignment with the country’s socioeconomic development priorities, financial capacity, and positive impact on the domestic labour market. "
                "The passing score is at least 70 points, and positive opinions from the relevant state bodies are also required. A registered application is normally reviewed within 20 working days; "
                "the Service may extend this by up to 10 working days when additional examination is necessary. If the application is approved, the person’s highly skilled migrant status is formalized by an electronic document."
            ),
            "tr": (
                "Yüksek Nitelikli Göçmen Programı, yabancıların ve vatansız kişilerin Azerbaycan’da ücretli çalışma faaliyetine katılma imkânlarını genişletmek amacıyla uygulanır. "
                "Başvuru, Yüksek Nitelikli Göçmen Portalındaki elektronik hesap üzerinden, başvuru formu ve destekleyici belgeler yüklenerek yapılır. "
                "Değerlendirme; mesleki deneyim, ülkenin sosyoekonomik gelişim öncelikleriyle uyum, mali yeterlilik ve iç işgücü piyasasına olumlu katkı ölçütlerine göre yapılır. "
                "Geçiş puanı en az 70 puandır; ayrıca ilgili devlet kurumlarının olumlu görüşü gereklidir. Portala kaydedilmiş başvuru normal olarak 20 iş günü içinde incelenir; "
                "ek inceleme gerekli olduğunda Hizmet bu süreyi en fazla 10 iş günü uzatabilir. Başvuru olumlu sonuçlanırsa kişinin yüksek nitelikli göçmen statüsü elektronik belge ile resmileştirilir."
            ),
            "ru": (
                "Программа высококвалифицированных мигрантов предназначена для расширения возможностей иностранцев и лиц без гражданства заниматься оплачиваемой трудовой деятельностью в Азербайджане. "
                "Заявление подаётся через электронный кабинет на Портале высококвалифицированных мигрантов вместе с анкетой и подтверждающими документами. "
                "Оценка проводится по критериям профессионального опыта, соответствия социально-экономическим приоритетам страны, финансовой обеспеченности и положительного влияния на внутренний рынок труда. "
                "Проходной балл составляет не менее 70 баллов; также требуются положительные заключения соответствующих государственных органов. Зарегистрированное на Портале заявление обычно рассматривается в течение 20 рабочих дней; "
                "при необходимости дополнительного исследования Служба может продлить этот срок до 10 рабочих дней. При положительном решении статус высококвалифицированного мигранта оформляется электронным документом."
            ),
        }
        return answers.get(language)

    def compose_application_instructions(self, documents: list[Document], language: str) -> str | None:
        """Return the official portal/application instructions in the user's language."""
        if not documents or not self._is_program_corpus(documents):
            return None

        answers = {
            "az": (
                "Yüksəkixtisaslı Miqrant Proqramında iştirak etmək istəyən əcnəbilər və vətəndaşlığı olmayan şəxslər "
                "Portalda qeydiyyatdan keçdikdən sonra elektron kabinet yaradaraq müraciət etməlidirlər. Tələb olunan məlumatları "
                "doldurun və sənədləri yükləyin. Ərizə-anketdə şəxsi və pasport məlumatları, təhsil, son illər üzrə iş təcrübəsi, "
                "dil bilikləri, Azərbaycana bağlılıq və mümkün iş təklifi barədə məlumatlar daxil edilir. Qiymətləndirmə üçün bütün "
                "sənədlər vacibdir. Sənədlər Azərbaycan, türk, ingilis və ya rus dilində olmadıqda, bu dillərdən birinə tərcümə edilməlidir. "
                "Müraciəti göndərməzdən əvvəl məlumatları bir daha yoxlayın. Düzəldilməsi mümkün çatışmazlıq aşkar olunarsa, bu barədə "
                "elektron kabinetə və elektron poçt ünvanına bildiriş göndərilir və çatışmazlıq bildirişdə göstərilən qaydada 3 iş günü ərzində "
                "aradan qaldırılmalıdır. Müraciət müsbət cavablandırıldıqda elektron sənəd elektron kabinetdə yerləşdirilir və elektron poçta bildiriş göndərilir. "
                "Sonrakı mərhələdə xarici dövlət qurumlarının verdiyi sənədlərin apostil edilmiş və ya leqallaşdırılmış surətlərinin Portala yüklənməsi tələb oluna bilər. "

                "Texniki problemlərlə bağlı info@pass.gov.az elektron poçt ünvanı, (012) 919 Çağrı Mərkəzi, xaricdən (+994 12) 565 61 17 nömrəsi və "
                "AZ1114, Bakı şəhəri, Binəqədi rayonu, 3123-cü məhəllə ünvanı ilə əlaqə saxlaya bilərsiniz."
            ),
            "en": (
                "Foreign nationals and stateless persons who wish to participate in the Highly Skilled Migrant Programme must register on the Portal, "
                "create an electronic cabinet, and submit an application. Complete the required information and upload the documents. The application form "
                "asks for personal and passport details, education, work experience in recent years, language skills, ties to Azerbaijan, and any possible job offer. "
                "All documents are important for the assessment. Documents not in Azerbaijani, Turkish, English, or Russian must be translated into one of those languages. "
                "Check the information once more before submitting the application. If a correctable deficiency is found, a notice is sent to the electronic cabinet and email address, "
                "and the deficiency must be corrected within 3 working days in accordance with the notice. If the application receives a positive decision, the electronic document is placed in the electronic cabinet and a notice is sent by email. "
                "At a later stage, the Portal may require apostilled or legalized copies of documents issued by foreign state authorities. For technical problems, contact info@pass.gov.az, call (012) 919, call from abroad at (+994 12) 565 61 17, or visit AZ1114, 3123 Block, Binagadi district, Baku."
            ),
            "tr": (
                "Yüksek Nitelikli Göçmen Programına katılmak isteyen yabancılar ve vatansız kişiler Portala kayıt olduktan sonra elektronik hesap oluşturarak başvurmalıdır. "
                "Gerekli bilgileri doldurun ve belgeleri yükleyin. Başvuru formunda kişisel ve pasaport bilgileri, eğitim, son yıllardaki iş deneyimi, dil bilgisi, "
                "Azerbaycan ile bağlar ve olası iş teklifi hakkında bilgiler yer alır. Değerlendirme için bütün belgeler önemlidir. Belgeler Azerbaycanca, Türkçe, İngilizce veya Rusça değilse, "
                "bu dillerden birine tercüme edilmelidir. Başvuruyu göndermeden önce bilgileri tekrar kontrol edin. Düzeltilebilir bir eksiklik tespit edilirse elektronik kabine ve e-posta adresine bildirim gönderilir; "
                "eksiklik bildirimde belirtilen şekilde 3 iş günü içinde giderilmelidir. Başvuru olumlu sonuçlandığında elektronik belge elektronik kabine yerleştirilir ve e-posta ile bildirim gönderilir. "
                "Daha sonraki aşamada yabancı devlet kurumlarınca düzenlenen belgelerin apostilli veya tasdikli kopyalarının Portala yüklenmesi istenebilir. Teknik sorunlar için info@pass.gov.az adresine yazabilir, "
                "(012) 919 numaralı Çağrı Merkezini veya yurt dışından (+994 12) 565 61 17 numarasını arayabilir ya da AZ1114, Bakü şehri, Binagadi ilçesi, 3123. blok adresine başvurabilirsiniz."
            ),
            "ru": (
                "Иностранцы и лица без гражданства, желающие участвовать в Программе высококвалифицированных мигрантов, должны зарегистрироваться на Портале, "
                "создать электронный кабинет и подать заявление. Заполните требуемые сведения и загрузите документы. В анкете указываются персональные и паспортные данные, образование, "
                "опыт работы за последние годы, языковые навыки, связь с Азербайджаном и возможное предложение о работе. Для оценки важны все документы. Документы не на азербайджанском, турецком, английском или русском языке "
                "должны быть переведены на один из этих языков. Перед отправкой заявления ещё раз проверьте сведения. Если выявлен устранимый недостаток, уведомление направляется в электронный кабинет и на электронную почту; "
                "недостаток необходимо устранить в течение 3 рабочих дней в порядке, указанном в уведомлении. При положительном решении электронный документ размещается в электронном кабинете, а уведомление направляется по электронной почте. "
                "На следующем этапе может потребоваться загрузить на Портал апостилированные или легализованные копии документов, выданных иностранными государственными органами. По техническим вопросам обращайтесь по адресу info@pass.gov.az, "
                "в Call Center по номеру (012) 919, из-за рубежа по номеру (+994 12) 565 61 17 или по адресу AZ1114, город Баку, Бинагадинский район, 3123-й квартал."
            ),
        }
        return answers.get(language)

    @classmethod
    def _compose_english(cls, q: str, e: str) -> str | None:
        if cls._any(q, "who is", "what is") and cls._any(e, "yüksəkixtisaslı miqrant", "yüksəkixtisaslı miqrant hesab olunur"):
            return (
                "A highly skilled migrant is a foreign national or stateless person whose application under the programme "
                "has been positively decided after evaluation. The rules require the passing score and a positive opinion "
                "from the relevant state authorities. (Rules, clauses 3.5–3.6)"
            )


        if (
    cls._any(q, "can highly skilled migrant work", "work in azerbaijan", "work permit")
    and cls._any(e, "iş icazəsi tələb olunmur", "64.0.20")
):
            return (
        "Yes. Programme winners do not need a work permit to work "
        "in their area of expertise in Azerbaijan."
    )
        if cls._any(q, "how many points", "passing score", "eligible", "qualify") and cls._all(e, "55", "20", "15", "10") and "70" in e:
            return (
                "At least 70 points are required. The four criteria are professional experience (0–55), alignment with "
                "the country’s socioeconomic priorities (0–20), financial support (0–15), and positive impact on the domestic "
                "labour market (0–10). (Assessment criteria, clause 2; Rules, clauses 3.1–3.6)"
            )
        if cls._any(q, "benefit", "benefits", "concession", "privilege") and cls._any(e, "sadələşdirilmiş viza", "iş icazəsi"):
            return (
                "Programme winners may use a simplified visa procedure through diplomatic missions, consulates or ASAN Visa. "
                "No work permit is required for work in the person’s area of expertise. Temporary residence may be granted "
                "for up to three years, and permanent residence may be applied for after two years of continuous temporary residence. "
                "(Programme benefits)"
            )
        if cls._any(q, "what documents", "which documents", "required documents") and cls._any(e, "ərizə-anket", "sərhədkeçmə sənədi"):
            return (
                "The application includes the electronic application form, a passport or other border-crossing document, "
                "and supporting documents relevant to the evaluation. Documents not in Azerbaijani, Turkish, English or Russian "
                "must be translated. (Rules, clauses 2.1–2.4)"
            )
        if cls._any(q, "next", "what should i do", "after winning", "winner") and cls._any(e, "elektron sənəd", "apostil"):
            return (
                "After receiving the electronic document, upload the required apostilled or legalized document copies to the Portal. "
                "The Service reviews those documents within three working days. (Rules, clauses 3.7–3.9)"
            )

        if cls._any(q, "how long", "how many days", "processing time") and cls._all(e, "20", "iş günü"):
            return "The application is reviewed within 20 working days after portal registration. The period may be extended by 10 working days when additional research is required. (Rules, clause 2.2)"
        return None

    @classmethod
    def _is_program_corpus(cls, documents: list[Document]) -> bool:
        for document in documents:
            metadata = document.metadata or {}
            if metadata.get("category") == "migration_program":
                return True
            name = str(metadata.get("document_name", "")).casefold()
            if any(token in name for token in cls._PROGRAM_NAMES):
                return True
        return False

    @staticmethod
    def _compact(value: str) -> str:
        return re.sub(r"\s+", " ", (value or "").casefold()).strip()

    @staticmethod
    def _all(value: str, *terms: str) -> bool:
        return all(term.casefold() in value for term in terms)

    @staticmethod
    def _any(value: str, *terms: str) -> bool:
        return any(term.casefold() in value for term in terms)
