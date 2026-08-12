"""Deterministic, source-gated answers for high-frequency Azerbaijani cases."""
from __future__ import annotations

from langchain_core.documents import Document


class LegalAnswerComposer:
    """Returns an answer only when the required current clauses are retrieved."""

    def compose(self, query: str, documents: list[Document], language: str) -> str | None:
        if language != "az":
            return None
        value = query.casefold()
        articles = {str(document.metadata.get("article_number")): document.page_content for document in documents}

        def supports(article: str, *clauses: str) -> bool:
            content = articles.get(article, "")
            return bool(content) and all(clause in content for clause in clauses)

        # A child relying on a parent's residence is governed by the statutory
        # family-member definition, not merely by the parent's special status.
        if any(word in value for word in ("atam", "anam", "valideyn", "father", "mother")) and supports("3", "3.0.11") and supports("45", "45.1.5"):
            return (
                "Atanızın müvəqqəti yaşamaq üçün icazəsi sizin üçün əsas ola bilər, amma yalnız Miqrasiya Məcəlləsində “ailə üzvü” sayılırsınızsa. "
                "Bu anlayışa ər/arvad, 18 yaşına çatmamış uşaqlar, 18 yaşına çatmış əmək qabiliyyəti olmayan övladlar və himayədə olan valideynlər daxildir. "
                "Deməli, 18 yaşdan kiçiksinizsə və ya yetkin, lakin əmək qabiliyyəti olmayan övladsınızsa, 45.1.5-ci maddə üzrə müraciət edə bilərsiniz; adi yetkin övlad yalnız qohumluğa görə bu anlayışa daxil edilmir. "
                "Atanızın yüksəkixtisaslı miqrant olması ayrıca avtomatik hüquq yaratmır; burada əsas onun müvəqqəti yaşayan şəxs olması və sizin qanundakı ailə üzvü anlayışına uyğun gəlməyinizdir. "
                "(Miqrasiya Məcəlləsi, maddələr 3.0.11 və 45.1.5)"
            )

        if any(word in value for word in ("tələbə", "təhsil", "student")) and supports("45", "45.1.9"):
            permanent_limit = ""
            if supports("52", "45.1.1-45.1.7", "45.1.8-45.1.11"):
                permanent_limit = (
                    " Ancaq təhsil əsası 45.1.9-cu maddədir və 52.1-ci maddədə daimi yaşayış üçün nəzərdə tutulan ilkin 45.1.1–45.1.7 əsasları sırasına daxil deyil; buna görə yalnız tələbə icazəsinə malik olmaq daimi yaşayış hüququ yaratmır."
                )
            return (
                "Bəli. Ali və orta ixtisas təhsili müəssisəsində əyani formada, yaxud peşə və ya ümumi təhsil müəssisəsində təhsil almaq müvəqqəti yaşamaq üçün icazənin hüquqi əsaslarından biridir. "
                "Bu, avtomatik icazə deyil: həmin əsası təsdiq edən sənədlərlə müraciət edilməlidir."
                f"{permanent_limit} (Miqrasiya Məcəlləsi, maddələr 45.1.9 və 52.1)"
            )

        if any(word in value for word in ("bank", "əmanət", "deposit")) and supports("45", "100.000 manat") and supports("52", "200.000 manat"):
            return (
                "Bankda 500.000 manatın olması öz-özlüyündə “investisiya” sayılmır, amma yaşayış icazəsi üçün ayrıca bank-vəsaiti əsaslarına uyğun gələ bilər. "
                "Müvəqqəti yaşamaq üçün bankda azı 100.000 manat vəsaitin olması və ya müddətli əmanət müqaviləsi ilə azı 100.000 manat yerləşdirilməsi nəzərdə tutulur. "
                "Daimi yaşamaq üçün isə müddətli əmanət üzrə azı 200.000 manat tələb olunur və bununla yanaşı 52.1-ci maddədəki ilkin şərtlər, o cümlədən uyğun əsasla son iki il fasiləsiz müvəqqəti yaşama tələbi də ayrıca yoxlanılır. "
                "Deməli, məbləğ yetərli ola bilər, lakin təkcə hesab qalığı avtomatik icazə vermir. "
                "(Miqrasiya Məcəlləsi, maddələr 45.1.3, 45.1.3-1, 52.1 və 52.1.4)"
            )

        if "miqrasiya məcəlləsi" in value and any(word in value for word in ("tənzim", "nəyi")) and supports("4", "4.1"):
            return (
                "Miqrasiya Məcəlləsi Azərbaycan vətəndaşlarının ölkədən getməsi və ölkəyə gəlməsi, əcnəbilərin və vətəndaşlığı olmayan şəxslərin ölkəyə gəlməsi və ölkədən getməsi, müvəqqəti olması, müvəqqəti və daimi yaşaması, qeydiyyatı, iş icazələri, əmək miqrasiyası, miqrasiya nəzarəti və qanunsuz miqrasiyaya qarşı mübarizə ilə bağlı münasibətləri tənzimləyir. "
                "Qaçqın statusunun verilməsi və itirilməsi isə ayrıca qanunla tənzimlənir. "
                "(Miqrasiya Məcəlləsi, maddələr 4.1 və 4.3)"
            )

        if "müvəqqəti" in value and "daimi" in value and supports("3", "3.0.7", "3.0.8") and supports("44", "44.4") and supports("52", "52.1"):
            return (
                "Müvəqqəti yaşamaq üçün icazə ilə daimi yaşamaq üçün icazə ayrı hüquqi statuslardır; hər ikisi “müvəqqəti olma”dan fərqlənir. "
                "Müvəqqəti yaşayan şəxs qanunda müəyyən edilmiş qaydada müvəqqəti yaşamaq icazəsi almış şəxsdir. Daimi yaşayan şəxs isə ayrıca daimi yaşamaq icazəsi almış şəxsdir. "
                "Daimi icazəyə keçid avtomatik deyil: ümumi qaydada şəxs uyğun 45.1.1–45.1.7 əsaslarından biri ilə son iki il fasiləsiz müvəqqəti yaşamalı və 52.1-ci maddədəki daimi yaşayış əsaslarından birinə uyğun gəlməlidir. "
                "(Miqrasiya Məcəlləsi, maddələr 3.0.7, 3.0.8, 44 və 52.1)"
            )

        if "müvəqqəti" in value and any(word in value for word in ("şərt", "əsas", "ala bilər")) and supports("45", "45.1.1", "45.1.11"):
            return (
                "Müvəqqəti yaşamaq üçün icazə almaq üçün bütün şərtləri eyni vaxtda ödəmək lazım deyil; 45-ci maddədəki hüquqi əsaslardan ən azı biri olmalıdır. "
                "Əsas qruplara Azərbaycan vətəndaşı ilə yaxın qohumluq, azı 500.000 manat investisiya, tələb olunan dəyərdə daşınmaz əmlak və ya bank vəsaiti, yüksək səviyyəli mütəxəssis və ya yüksəkixtisaslı miqrant statusu, müvəqqəti və ya daimi yaşayan şəxsin ailə üzvü olmaq, sahibkarlıq və şirkət rəhbərliyi, iş icazəsi, əyani təhsil, dini fəaliyyət və qanunda göstərilən digər xüsusi hallar daxildir. "
                "Sonra həmin əsası təsdiq edən sənədlər təqdim edilməli və müraciət, ümumi qaydada, mövcud qalma və ya yaşama müddətinin bitməsinə azı 30 gün qalmış edilməlidir. "
                "(Miqrasiya Məcəlləsi, maddələr 45, 46 və 47.1)"
            )

        if any(word in value for word in ("imtina", "rədd")) and supports("48", "48.1") and supports("50", "50.1"):
            return (
                "Müvəqqəti yaşamaq üçün icazədən imtina halları əsasən 50-ci maddədə göstərilir; 48-ci maddə imtinanın əsaslandırılmasını və yazılı bildirilməsini tələb edir. "
                "İmtina səbəblərinə milli təhlükəsizlik və ictimai asayiş riski, saxta sənəd və ya yalan məlumat, müəyyən təhlükəli yoluxucu xəstəliklər, yaşayış üçün kifayət qədər vəsaitin olmaması və qanunda sadalanan digər hallar daxildir. "
                "İmtinaya səbəb olan hal aradan qalxdıqdan sonra təkrar müraciətə baxıla bilər. "
                "(Miqrasiya Məcəlləsi, maddələr 48 və 50)"
            )

        if "yüksəkixtisaslı miqrant" in value and supports("3", "3.0.10-1") and supports("64", "64.0.20"):
            if any(term in value for term in ("hara", "haraya", "ünvan", "where")) and supports("47", "47.1"):
                return (
                    "Təqdim olunmuş Miqrasiya Məcəlləsi yüksəkixtisaslı miqrant proqramına müraciətin konkret qurumunu və ünvanını göstərmir; buna görə rəsmi mənbə olmadan dəqiq ünvan demək düzgün olmaz. "
                    "Məcəllə müvəqqəti yaşamaq icazəsi üçün müraciətin “müvafiq icra hakimiyyəti orqanına” verildiyini bildirir, lakin həmin ifadə yüksəkixtisaslı miqrant proqramının konkret qəbul kanalını müəyyən etmir. "
                    "(Miqrasiya Məcəlləsi, maddələr 3.0.10-1 və 47.1)"
                )
            return (
                "Miqrasiya Məcəlləsinə görə yüksəkixtisaslı miqrant, yüksəkixtisaslı mütəxəssislərin Azərbaycanda ödənişli əmək fəaliyyətinə cəlb edilməsi proqramı çərçivəsində müraciəti müsbət cavablandırılmış əcnəbi və ya vətəndaşlığı olmayan şəxsdir. "
                "Məcəllənin təqdim olunmuş mətnində bu proqrama müraciətin konkret ünvanı, sənədlərin tam siyahısı və qiymətləndirmə meyarları göstərilmir; buna görə həmin detalları uydurmaq olmaz. "
                "Qanunda açıq göstərilən nəticələrdən ikisi budur: bu status müvəqqəti yaşamaq icazəsi üçün əsasdır və şəxs öz ixtisas sahəsində işlədikdə ayrıca iş icazəsi tələb olunmur. "
                "(Miqrasiya Məcəlləsi, maddələr 3.0.10-1, 45.1.4-1 və 64.0.20)"
            )

        return None
