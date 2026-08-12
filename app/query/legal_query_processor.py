"""Four-language legal query planning for the programme RAG pipeline.

The official corpus stays in Azerbaijani.  Foreign-language questions are
therefore searched twice: once in their original language with BGE-M3 and once
as a deterministic Azerbaijani legal query.  BM25 receives Azerbaijani queries
only, while the answer model still sees the original question and must answer
in the detected language.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from app.query.query_expander import QueryExpander
from app.query.query_normalizer import QueryNormalizer


@dataclass(frozen=True)
class LegalQueryPlan:
    detected_language: str
    normalized_query: str
    legal_query_az: str
    legal_stage: str
    vector_queries: list[str]
    bm25_queries: list[str]
    rerank_query: str


@dataclass(frozen=True)
class _Rule:
    stage: str
    pattern: str
    legal_query_az: str


class LegalQueryProcessor:
    """Translate legal intent, not free-form prose, into Azerbaijani search terms."""

    _RULES = (
        _Rule(
            "post_approval_steps",
            r"(?=.*(?:qalib\s+ol(?:du|an|muş)?|müsbət cavab|elektron sənəd.*(?:ald|əldə)|winner|won|approved|positive decision|побед|одобр|kazand|olumlu karar))(?=.*(?:sonra|növbəti|nə etm|what.*next|next step|after|что делать|после|sonra ne|ne yap))",
            "proqram qalibi elektron sənəd apostil leqallaşdırma Azərbaycana gəlməzdən əvvəl 1 il Portala yükləmə 3 iş günü ilk daxilolmadan sonra 180 gün fəaliyyət gəlir 4.2.3 4.4",
        ),
        _Rule(
            "programme_benefits",
            r"(?=.*(?:imtiyaz|g\u00fcz\u0259\u015ft|q\u00fcz\u0259\u015ft|fayda|\u00fcst\u00fcnl\u00fck|benefit|benefits|privilege|concession|avantaj|ayr\u0131cal\u0131q|\u043b\u044c\u0433\u043e\u0442|\u043f\u0440\u0435\u0438\u043c\u0443\u0449\u0435\u0441\u0442\u0432))(?=.*(?:proqram|program|qalib|winner|kazanan|\u043f\u043e\u0431\u0435\u0434|migrant|miqrant|\u043c\u0438\u0433\u0440))",
            "proqram imtiyazlar\u0131 sad\u0259l\u0259\u015fdirilmi\u015f viza diplomatik n\u00fcmay\u0259nd\u0259lik konsulluq ASAN Visa i\u015f icaz\u0259si m\u00fcv\u0259qq\u0259ti ya\u015fama 3 il daimi ya\u015fama 2 il ail\u0259 \u00fczvl\u0259ri 180 g\u00fcn Proqram imtiyazlar\u0131",
        ),
        _Rule(
            "programme_overview",
            r"(?=.*(?:proqram|program|programme|программ))(?=.*(?:haqqında|barədə|məlumat|ümumi|general|overview|tell me|information|информац|общие свед|hakkında|bilgi|genel))",
            "Yüksəkixtisaslı Miqrant Proqramı ümumi məlumat Portal elektron kabinet qiymətləndirmə 70 bal 20 iş günü elektron sənəd Qaydalar 1.1 2.1 2.2 3.5 3.7",
        ),
        _Rule("evaluation_decision", r"(?=.*(?:65|70|bal|point|score|балл|puan))(?=.*(?:qalib|avtomatik|kifayət|winner|approved|enough|automatic|одобрен|достаточ|автомат|побед|kazanan|yeterli|onay))", "keçid balı 70 bal müraciətin avtomatik müsbət cavablandırılmaması aidiyyəti dövlət orqanlarının müsbət rəyi Qaydalar 3.5 3.6 4.1"),
        _Rule("activation_review", r"(?=.*(?:aktiv|qüvvəyə|activation|effective|вступ|актив|etkin|yürür))(?=.*(?:sənəd|document|документ|belge))(?=.*(?:neçə|how many|сколько|kaç|review|yoxla|провер|incele))(?=.*(?:gün|day|дн|gün))", "elektron sənədin qüvvəyə minməsi üçün yüklənmiş sənədlərə 3 iş günü ərzində baxılması Qaydalar 3.8"),
        _Rule("document_activation", r"(?=.*(?:sənəd|document|документ|belge))(?=.*(?:qüvvəyə|minm|aktiv|təsdiq|effective|activate|force|вступ|актив|yürür|etkin|onay))", "elektron sənəd əldə edildikdən sonra qüvvəyə minməsi Azərbaycana gəlməzdən əvvəl 1 il apostil leqallaşdırılmış sənədlərin Portala yüklənməsi 3 iş günü bildiriş Qaydalar 3.8"),
        _Rule("income_maintenance", r"(?:gəlir|income|доход|gelir).*(?:qüvv|valid|ləğv|cancel|аннул|iptal)|(?:sənəd|document|документ|belge).*(?:gəlir|income|доход|gelir)", "elektron sənədin qüvvədə qalması gəlir tələbi hər 180 gün orta aylıq gəlir minimum əməkhaqqının 10 misli son 60 gün 20 misli Qaydalar 4.2.3"),
        _Rule("activity_start", r"(?=.*(?:azərbaycan|azerbaijan|азербайджан|azerbaycan))(?=.*(?:gələndən|ilk daxil|first entr|after|перв.*въезд|после|ilk giriş|geld))(?=.*(?:fəaliyyət|işə|activity|work|деятель|работ|faaliyet|işe|başla))", "Azərbaycana ilk daxil olduqdan sonra 180 gün ərzində mütəxəssis olduğu sahə üzrə fəaliyyətə başlama Qaydalar 4.2.4"),
        _Rule("activity_stay_extension", r"(?=.*(?:öz iradəmdən asılı olmayan|iradəsindən asılı olmayan|beyond.*control|не зависящ|iradesi dışında))(?=.*(?:fəaliyyət|activity|work|деятель|faaliyet))(?=.*(?:qalma müddət|stay|extend|пребыван|продл|kalış|uzat))", "yüksəkixtisaslı miqrant ixtisası üzrə fəaliyyətə öz iradəsindən asılı olmayan səbəbdən başlaya bilmədikdə müvəqqəti olma müddətinin uzadılması Miqrasiya Məcəlləsi 40.0.6"),
        _Rule("activity_reporting", r"(?=.*(?:gəlir|fəaliyyət|income|activity|доход|деятель|gelir|faaliyet))(?=.*(?:hesabat|məlumat|report|submit|сведен|отчет|bildir|rapor|göndər|подавать))", "fəaliyyət və gəlir barədə hər 180 günlük dövr başa çatdıqdan sonra növbəti 3 iş günü ərzində elektron kabinetdən məlumat təqdim edilməsi Qaydalar 4.4"),
        _Rule("travel_deadline", r"(?=.*(?:sənəd|document|документ|belge))(?=.*(?:gəlm|səfər|travel|arriv|приех|въезд|seyahat|gelm|azerbaijan|азербайджан))(?=.*(?:aldıq|alıb|receiv|получ|ald|deadline|son müddət|срок))", "elektron sənədi əldə etdikdən sonra Azərbaycana səfər son müddət etibarlılıq ləğv Qaydalar 3.9 4.2.5"),
        _Rule("another_specialty", r"(?:başqa|another|other|друг|başka).*(?:ixtisas|profession|special|професс|peşə|meslek)", "elektron sənəd qüvvədə olduğu müddətdə başqa ixtisas sahəsi üzrə yenidən qiymətləndirmə Qaydalar 3.10"),
        _Rule("document_validity", r"^(?!.*(?:pasport|passport|паспорт|dəyiş|change|измен|uyğun gəlm|səhv|match|incorrect|совпад|ошиб|başqa|another|друг|travel|səfər|приех))(?=.*(?:elektron|electronic|электрон|elektronik|bu sənəd))(?=.*(?:sənəd|document|документ|belge))(?=.*(?:neçə il|neçə illik|müddət|valid|expire|срок действия|окончания|действует|kaç yıl|geçerl|yenilən))", "elektron sənəd 5 il müddətinə verilir müddəti bitdikdə yenidən qiymətləndirmə Qaydalar 3.9"),
        _Rule("identity_change", r"(?=.*(?:pasport|passport|паспорт|kimlik|identity document))(?=.*(?:dəyiş|change|измен|değiş))(?=.*(?:məlumat|report|bildir|сообщ|xəbər|haber|how soon|nə vaxt|срок))", "sərhədkeçmə sənədində məlumat dəyişdikdə elektron kabinet vasitəsilə 10 iş günü ərzində məlumat verilməsi Qaydalar 3.11"),
        _Rule("document_mismatch", r"(?:elektron|electronic|электрон|elektronik).*(?:sənəd|document|документ|belge).*(?:uyğun gəlm|səhv|match|incorrect|совпад|ошиб|uyuş|hata)", "elektron sənəddə məlumatların sərhədkeçmə sənədinə uyğun gəlməməsi etibarsız Qaydalar 3.13 5.2.7"),
        _Rule("false_information", r"(?:saxta|yanlış məlumat|səhv məlumat|false|fake|incorrect information|поддель|ложн|sahte|yanlış bilgi)", "saxta sənəd həqiqətə uyğun olmayan məlumat müraciətdən imtina elektron sənədin ləğvi Qaydalar 4.1.2 4.2.2"),
        _Rule("reapplication", r"(?=.*(?:imtina|rədd|ləğv|refusal|cancel|denial|отказ|аннул|ret|iptal))(?=.*(?:yenidən|təkrar|reapply|again|повтор|tekrar))", "imtina və ya elektron sənədin ləğvindən sonra təkrar müraciət müddəti Qaydalar 6.1"),
        _Rule("appeal", r"(?=.*(?:imtina|rədd|ləğv|refusal|cancel|отказ|аннул|ret|iptal))(?=.*(?:şikayət|etiraz|appeal|обжал|itiraz))", "imtina və elektron sənədin ləğvi qərarından inzibati və məhkəmə qaydasında şikayət Qaydalar 6.2"),
        _Rule("correctable_deficiency", r"(?:çatışmaz|sənəddə səhv|correctable|deficien|устраним|недостат|eksik|belgede hata)", "sənədlərdə aradan qaldırılması mümkün çatışmazlıq 3 iş günü aradan qaldırılmadıqda imtina Qaydalar 2.3 4.1.4"),
        _Rule("review_extension", r"(?:əlavə araşdır|yoxlama uz|extended|additional investigation|additional review|дополнительн.*провер|продлен|ek inceleme|uzat)", "müraciətə baxılma müddəti əlavə araşdırma 10 iş günü uzadılır Qaydalar 2.2"),
        _Rule("application_review", r"^(?!.*(?:müvəqqəti yaş|oturum|temporary residence|временн.*прожив|geçici otur))(?=.*(?:müraciət|cavab|application|review|заявлен|рассмотр|başvuru|cevap))(?=.*(?:neçə gün|neçə iş günü|how many.*day|working day|сколько.*дн|рабочих дней|kaç.*gün|müddət|срок|günə gəlir))", "portalda qeydiyyata alınmış müraciətə 20 iş günü ərzində baxılması Qaydalar 2.2"),
        _Rule("authority_timeout", r"(?=.*(?:qurum|authority|орган|kurum))(?=.*(?:cavab verm|vaxtında|does not|on time|не\s+(?:вовремя|выставляет|предоставляет|дает)|yanıt vermez|zamanında))", "aidiyyəti dövlət orqanı vaxtında bal və ya rəy təqdim etmədikdə maksimum bal müsbət rəy Qaydalar 3.4"),
        _Rule("authority_assessment_time", r"(?=.*(?:qurum|authority|authorities|орган|kurum))(?=.*(?:qiymətləndirm|score|opinion|bal|балл|заключ|değerlendir))(?=.*(?:gün|day|дн|gün))", "aidiyyəti dövlət orqanlarının bal və rəy təqdim etməsi 10 iş günü Qaydalar 3.3"),
        _Rule("assessment_authorities", r"(?=.*(?:qurum|orqan|authorit|орган|kurum))(?=.*(?:meyar|bal|criteria|score|критер|балл|kriter|puan))", "ixtisas təcrübəsi sosial-iqtisadi uyğunluq maliyyə təminatı daxili əmək bazarı meyarlarını qiymətləndirən dövlət orqanları Meyarlar 3.1 3.2 3.5 3.6"),
        _Rule("financial_assessment", r"(?!.*(?:maximum|maximal|maksimum|ən çox|максим))(?=.*(?:maliyyə|financial|финансов|mali))(?=.*(?:nəyə|what|nəzərə|consider|учиты|neye|göstəric|baxır|оцен))(?=.*(?:bal|score|assessment|qiymət|оцен|puan|değerl|təminat|capacity|обеспеч))", "maliyyə təminatı qiymətləndirilməsi son 2 il illik gəlir bank hesabında pul vəsaiti Meyarlar 3.5"),
        _Rule("education_assessment", r"(?=.*(?:diplom|təhsil|sertifikat|education|certificate|university|образован|сертификат|eğitim|üniversite|sertifika))(?=.*(?:bal|assessment|consider|qiymət|учиты|puan|değerl|nəzərə|влияет))", "ixtisas sahəsində təhsil diplom sertifikat peşə nailiyyətləri iş təcrübəsi qiymətləndirilməsi Meyarlar 3.1"),
        _Rule("experience_assessment", r"(?=.*(?:təcrübə|freelance|özünüməşğul|experience|self-employ|опыт|самозан|tecrübe|serbest|öz istihdam))(?=.*(?:neçə il|period|count|nəzərə|период|учиты|kaç yıl|sayıl|засчиты))", "son 10 ildə ixtisas sahəsində iş təcrübəsi əmək müqaviləsi mülki müqavilə özünüməşğulluq Meyarlar 3.1"),
        _Rule("experience_score", r"(?=.*(?:təcrübə|experience|опыт|tecrübe))(?=.*(?:maksimum|ən çox|maximum|max|максим|en fazla|çox))(?=.*(?:bal|point|score|балл|puan))", "ixtisas sahəsində iş təcrübəsi maksimum 55 bal Meyarlar 2 3.1"),
        _Rule("socioeconomic_score", r"(?=.*(?:sosial|iqtisadi|prioritet|socioeconomic|priorit|социально|приоритет|sosyo|öncelik))(?=.*(?:bal|point|score|балл|puan))", "sosial-iqtisadi inkişaf prioritet istiqamətləri uyğunluq maksimum 20 bal Meyarlar 2 3.2"),
        _Rule("financial_score", r"(?=.*(?:maliyyə|pul|gəlir|financial|income|money|финансов|доход|mali|gelir|para))(?=.*(?:bal|point|score|балл|puan))", "maliyyə təminatı maksimum 15 bal Meyarlar 2 3.5"),
        _Rule("labour_market_score", r"(?=.*(?:əmək bazar|labor market|labour market|рынок труда|işgücü piyas|iş piyas))(?=.*(?:bal|point|score|балл|puan))", "daxili əmək bazarına müsbət təsir maksimum 10 bal Meyarlar 2 3.6"),
        _Rule("passing_score", r"(?:keçid|keçmək|minimum|passing|проходн|minimal|geçiş|geçmek).*(?:bal|point|score|балл|puan)", "yüksəkixtisaslı miqrant qiymətləndirmə keçid balı minimum 70 bal Qaydalar 3.5"),
        _Rule("assessment_criteria", r"(?:meyar|nəyə görə.*bal|balı nəyə|bali neye|criteria|main criteria|assess|критер|оцени|kriter|değerlendir)", "qiymətləndirmə meyarları ixtisas təcrübəsi 55 sosial-iqtisadi uyğunluq 20 maliyyə təminatı 15 daxili əmək bazarına təsir 10 Meyarlar 2"),
        _Rule("positive_decision", r"(?:müsbət nəticə|qalib olsam.*bil|positive decision|notified|положительн.*решен|уведом|olumlu karar|kazand.*öğren)", "müraciətin müsbət cavablandırılması elektron sənədin tərtib edilməsi elektron kabinet və elektron poçt bildirişi Qaydalar 3.7"),
        _Rule("form_languages", r"(?=.*(?:ərizə|forma|form|anket|application|анкет|форма))(?=.*(?:hansı dil|dildə|language|languages|язык|языках|hangi dil))", "elektron ərizə-anketin Azərbaycan türk ingilis rus dillərində doldurulması Qaydalar 2.1"),
        _Rule("egov_documents", r"(?:elektron hökumət|dövlət sistem|electronic government|government system|электронного правитель|государствен.*систем|e-devlet|devlet sistem)", "Elektron Hökumət İnformasiya Sistemindən əldə edilən sənədlərin ayrıca təqdim edilməməsi Qaydalar 2.1"),
        _Rule("document_translation", r"(?=.*(?:sənəd|document|документ|belge))(?=.*(?:başqa dil|dildə|four accepted languages|not in.*language|язык|языков|başka dil|dört.*dil))", "Azərbaycan türk ingilis rus dillərindən başqa dildə sənəd tərcümə notariat təsdiqi Qaydalar 2.4"),
        _Rule("initial_documents", r"(?=.*(?:sənəd|document|документ|belge|yüklə|attach|прилож|yükle))(?=.*(?:ilkin|initial|первонач|ilk|müraciət|application|заявлен|başvuru))", "ilkin proqram müraciəti elektron ərizə-anket sərhədkeçmə sənədi məlumatları təsdiq edən sənədlər Qaydalar 2.1"),
        _Rule("application_channel", r"(?=.*(?:portal|portalda|qeydiyyat|qeydiyyatdan|register|registration|зарегистр|kayd|kayıt))(?=.*(?:necə|how|where|nasıl|nereden|как|где|müraciət|apply|başvur|başvuru))", "Yüksəkixtisaslı miqrant portal elektron kabinet qeydiyyat proqram müraciəti Qaydalar 1.2 2.1"),
        _Rule("application_channel", r"(?!.*(?:viza|visa|виза|oturum|residence|прожив))(?=.*(?:müraciət|apply|подать|başvur))(?=.*(?:hardan|haraya|necə|where|how|где|как|nereden|nasıl|təqdim))", "Yüksəkixtisaslı miqrant portal elektron kabinet vasitəsilə proqram müraciəti Qaydalar 1.2 2.1"),
        _Rule("programme_audience", r"^(?!.*(?:ailə|family|семь|aile)).*(?:kimlər|kim.*qoş|hansı şəxslər|hansı şəxslərə|who.*eligible|who.*apply|кто.*право|кто.*подать|kimler|kim.*başvur)", "proqrama müraciət edən əcnəbilər və vətəndaşlığı olmayan şəxslər Qaydalar 1.1 2.1"),
        _Rule("programme_purpose", r"(?:məqsəd|nə üçündür|ne ucundur|main purpose|what is (?:this|the) program for|цель|для чего.*программ|amaç|program ne için)", "Yüksəkixtisaslı Miqrant Proqramının məqsədi əcnəbilər və vətəndaşlığı olmayan şəxslər Azərbaycanda haqqı ödənilən əmək fəaliyyəti Qaydalar 1.1 1.4 Miqrasiya Məcəlləsi 3.0.10-1"),
        _Rule("data_sharing", r"(?=.*(?:məlumat|data|information|данн|bilgi))(?=.*(?:işəgötürən|şirkət|employer|company|работодател|işveren|şirket))(?=.*(?:razılıq|icazə|consent|permission|condition|услов|соглас|разреш|onay|izin|paylaş|shared|передан|verirlər))", "portalda qeydiyyatdan keçmiş işəgötürənlərlə məlumatların yalnız razılıq olduqda paylaşılması ərizə-anket 23-cü hissə Proqram imtiyazları"),
        _Rule("business_visa_duration", r"(?=.*(?:işgüzar səfər viz|business visa|делов.*виз|iş viz|ticari viz))(?=.*(?:nə qədər qal|how long|stay|сколько.*наход|kaç gün|ne kadar kal))", "işgüzar səfər vizası ilə Azərbaycan Respublikasında qalma müddəti Miqrasiya Məcəlləsi 26.2"),
        _Rule("visa_channel", r"(?=.*(?:viza|visa|виз))(?=.*(?:hardan|haradan|where|border|sərhəd|hava liman|где|границ|аэропорт|nereden|sınır|havaalan|müraciət|apply|оформить))", "sadələşdirilmiş işgüzar səfər vizası diplomatik nümayəndəlik konsulluq ASAN Visa sərhəd buraxılış məntəqəsi Proqram imtiyazları Miqrasiya Məcəlləsi 26.1"),
        _Rule("visa_benefit", r"(?=.*(?:viza|visa|виз))(?=.*(?:güzəşt|benefit|winner|qalib|льгот|побед|avantaj|kazanan|sadələş|упрощ))", "proqram qalibi sadələşdirilmiş işgüzar səfər vizası elektron sənəd diplomatik nümayəndəlik konsulluq ASAN Visa Proqram imtiyazları Miqrasiya Məcəlləsi 26.1"),
        _Rule("family_work_permit", r"(?=.*(?:həyat yoldaş|spouse|супруг|eş|yoldaşım))(?=.*(?:23|övlad|child|дет|çocuk|uşaq))(?=.*(?:iş|work|работ|çalış))", "yüksəkixtisaslı miqrantın həyat yoldaşı və 23 yaşına çatmamış övladları iş icazəsi daxili əmək bazarı tələbləri nəzərə alınmadan Miqrasiya Məcəlləsi 51.5 Proqram imtiyazları"),
        _Rule("work_permit", r"(?:iş icaz|işləyə|iş icazəsi|work permit|разрешен.*работ|çalışma izni)", "proqram qalibi mütəxəssis olduğu sahə üzrə iş icazəsi tələb olunmur Miqrasiya Məcəlləsi 64.0.20 Proqram imtiyazları"),
        _Rule("temporary_residence_duration", r"^(?!.*(?:before|expire|до окончания|за сколько|ən gec|nə vaxt))(?=.*(?:müvəqqəti|oturum|temporary residence|временн.*прожив|geçici oturum))(?=.*(?:neçə il|neçə illik|maximum duration|how long|maximal|максимальн.*срок|kaç yıl|illik))", "yüksəkixtisaslı miqrant müvəqqəti yaşamaq üçün icazə 3 ilədək Miqrasiya Məcəlləsi 49.2"),
        _Rule("temporary_residence_electronic_application", r"(?=.*(?:müvəqqəti|oturum|temporary residence|временн.*прожив|geçici oturum))(?=.*(?:elektron qaydada|online|electronic|электрон|çevrimiçi|elektronik))(?=.*(?:müraciət|apply|подать|başvur))", "müvəqqəti yaşamaq üçün icazəyə elektron qaydada müraciət Miqrasiya Məcəlləsi 47.4"),
        _Rule("temporary_residence_deadline", r"(?=.*(?:müvəqqəti|oturum|temporary residence|временн.*прожив|geçici oturum))(?=.*(?:ən gec|neçə gün qalmış|before.*expire|stay expires|до окончания|за сколько|ne zaman|son gün|nə vaxt))(?=.*(?:müraciət|apply|подать|başvur))", "müvəqqəti yaşamaq üçün icazəyə mövcud qalma müddətinin bitməsinə azı 30 gün qalmış müraciət Miqrasiya Məcəlləsi 47.1"),
        _Rule("temporary_residence_opinion", r"(?=.*(?:müvəqqəti|oturum|temporary residence|временн.*прожив|geçici oturum))(?=.*(?:rəy|opinion|process|заключ|görüş))(?=.*(?:gün|day|дн|gün))", "yüksəkixtisaslı miqrant və ailə üzvləri müvəqqəti yaşama icazəsi rəy 5 iş günü Miqrasiya Məcəlləsi 47.6 47.7"),
        _Rule("absence_rule", r"(?=.*(?:90|180|uzun müddət|long.*outside|outside azerbaijan|вне азербайджан|yurt dışında|xaricdə))(?=.*(?:oturum|residence|yaşama|прожив|ikamet|ləğv|cancel|аннул|yüksəkixtisaslı|highly qualified|высококвалифиц))", "180 gün ərzində 90 gündən çox Azərbaycandan kənarda olma məhdudiyyətinin yüksəkixtisaslı miqranta tətbiq edilməməsi Miqrasiya Məcəlləsi 50.1.8 50.3 Proqram imtiyazları"),
        _Rule("permanent_residence_opinion", r"(?=.*(?:daimi|permanent residence|постоянн.*прожив|kalıcı oturum))(?=.*(?:sənəd|document|документ|belge))(?=.*(?:rəy|opinion|заключ|görüş))(?=.*(?:gün|day|дн|gün))", "yüksəkixtisaslı miqrantın daimi yaşamaq üçün icazə sənədləri üzrə rəy 5 iş günü Miqrasiya Məcəlləsi 54.7"),
        _Rule("permanent_residence_duration", r"(?=.*(?:daimi|permanent residence|постоянн.*прожив|kalıcı oturum))(?=.*(?:neçə il müddət|how many years|validity|сколько лет|срок действия|kaç yıl|geçerlilik))", "daimi yaşamaq üçün icazə 5 il müddətinə verilir Miqrasiya Məcəlləsi 54.12"),
        _Rule("permanent_residence_time", r"^(?!.*(?:dil|language|rights|duties|язык|прав|обязан|test|imtahan))(?=.*(?:daimi|permanent residence|постоянн.*прожив|kalıcı oturum))(?=.*(?:nə vaxt|when may|2 il|когда.*подать|2 года|ne zaman|2 yıl|keçə))", "yüksəkixtisaslı miqrant 2 il fasiləsiz müvəqqəti yaşadıqdan sonra daimi yaşamaq üçün icazəyə müraciət Miqrasiya Məcəlləsi 52.1 Qeyd 4 Proqram imtiyazları"),
        _Rule("permanent_financial_exemption", r"(?=.*(?:daimi|permanent residence|постоянн.*прожив|kalıcı oturum))(?=.*(?:maddi|pul təminat|financial support|proof.*fund|финансов|mali destek|arayış|document))", "yüksəkixtisaslı miqrant daimi yaşama müraciəti maddi təminat sənədi tələb edilmir Miqrasiya Məcəlləsi 53.1.7 55.0.6 Proqram imtiyazları"),
        _Rule("permanent_language_exemption", r"(?=.*(?:daimi|permanent residence|постоянн.*прожив|kalıcı oturum))(?=.*(?:dil|language|rights|duties|язык|прав|обязан|dil sınav|hak|yüküml|imtahan))", "yüksəkixtisaslı miqrant daimi yaşama dövlət dili hüquq və vəzifələr biliyinin yoxlanılmasından azaddır Miqrasiya Məcəlləsi 54.5 Proqram imtiyazları"),
        _Rule("family_members", r"(?=.*(?:ailə|family|семь|aile))(?=.*(?:kim|which|who|член|hansı|üyeler|gətir|bring|привез|benefit|льгот))", "yüksəkixtisaslı miqrantın ailə üzvləri həyat yoldaşı 18 yaşına çatmamış uşaqlar əmək qabiliyyəti olmayan övladlar himayədə valideynlər Miqrasiya Məcəlləsi 3.0.11 Proqram imtiyazları"),
    )

    _GENERIC_TRANSLATIONS = {
        "en": {
            "highly qualified migrant": "yüksəkixtisaslı miqrant",
            "highly skilled migrant": "yüksəkixtisaslı miqrant",
            "application": "müraciət",
            "electronic document": "elektron sənəd",
            "temporary residence": "müvəqqəti yaşamaq üçün icazə",
            "permanent residence": "daimi yaşamaq üçün icazə",
            "work permit": "iş icazəsi",
            "family member": "ailə üzvü",
            "points": "bal",
        },
        "ru": {
            "высококвалифицированный мигрант": "yüksəkixtisaslı miqrant",
            "заявление": "müraciət",
            "электронный документ": "elektron sənəd",
            "временное проживание": "müvəqqəti yaşamaq üçün icazə",
            "постоянное проживание": "daimi yaşamaq üçün icazə",
            "разрешение на работу": "iş icazəsi",
            "член семьи": "ailə üzvü",
            "баллов": "bal",
        },
        "tr": {
            "yüksek nitelikli göçmen": "yüksəkixtisaslı miqrant",
            "yüksek vasıflı göçmen": "yüksəkixtisaslı miqrant",
            "başvuru": "müraciət",
            "elektronik belge": "elektron sənəd",
            "geçici oturma izni": "müvəqqəti yaşamaq üçün icazə",
            "daimi oturma izni": "daimi yaşamaq üçün icazə",
            "çalışma izni": "iş icazəsi",
            "aile üyesi": "ailə üzvü",
            "puan": "bal",
        },
    }

    def __init__(self, normalizer: QueryNormalizer, expander: QueryExpander) -> None:
        self.normalizer = normalizer
        self.expander = expander

    async def build(self, contextual_query: str, language: str) -> LegalQueryPlan:
        normalized = self._normalize_input(contextual_query, language)
        stage, legal_query = self._legal_query(normalized, language)
        expanded = await self.expander.expand(legal_query)
        bm25_queries = self._deduplicate([legal_query, *expanded])[:3]
        if language == "az":
            # Azerbaijani has already been normalized into the document's
            # legal terminology. A second vector pass over the colloquial
            # wording adds CPU cost without adding a cross-language signal.
            vector_queries = [legal_query]
        else:
            # Required multilingual path: original-language vector retrieval
            # plus Azerbaijani vector/BM25 retrieval.
            vector_queries = self._deduplicate([normalized, legal_query])
        return LegalQueryPlan(
            detected_language=language,
            normalized_query=normalized,
            legal_query_az=legal_query,
            legal_stage=stage,
            vector_queries=vector_queries,
            bm25_queries=bm25_queries,
            rerank_query=legal_query,
        )

    def is_program_related(self, query: str) -> bool:
        value = self._compact(query)
        return bool(re.search(
            r"yüksək|yuksek|miqrant|migrant|мигран|göçmen|proqram|program|программ|"
            r"elektron sənəd|electronic document|электронн|elektronik belge|portal|"
            r"oturum|residence|прожив|yaşama|yasama|iş icaz|work permit|разрешен.*работ|çalışma izni",
            value,
        ))

    def _legal_query(self, normalized: str, language: str) -> tuple[str, str]:
        for rule in self._RULES:
            if re.search(rule.pattern, normalized, flags=re.IGNORECASE):
                # The rule already carries the authoritative score, age or
                # deadline needed for retrieval. The user's own value remains
                # in the original question supplied to the answer model; adding
                # it here fragments cache keys and can bias legal retrieval.
                return rule.stage, rule.legal_query_az
        translated = normalized
        for source, target in self._GENERIC_TRANSLATIONS.get(language, {}).items():
            translated = translated.replace(source, target)
        return "general_programme", f"yüksəkixtisaslı miqrant proqramı {translated}".strip()

    def _normalize_input(self, query: str, language: str) -> str:
        value = self._compact(query)
        if language == "az":
            return self.normalizer.normalize(value)
        return value.strip(" .,_-")

    @staticmethod
    def _compact(value: str) -> str:
        normalized = unicodedata.normalize("NFKC", value or "").casefold()
        # Unicode case-folding turns Turkish/Azerbaijani capital İ into
        # ``i`` plus COMBINING DOT ABOVE, which breaks ordinary legal terms
        # such as "İşgüzar" during regex matching and BM25 tokenization.
        normalized = normalized.replace("\u0307", "")
        return re.sub(r"\s+", " ", normalized).strip()

    @staticmethod
    def _deduplicate(items: list[str]) -> list[str]:
        result: list[str] = []
        seen: set[str] = set()
        for item in items:
            cleaned = re.sub(r"\s+", " ", item or "").strip()
            key = cleaned.casefold()
            if cleaned and key not in seen:
                seen.add(key)
                result.append(cleaned)
        return result
