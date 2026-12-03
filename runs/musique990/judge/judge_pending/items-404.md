Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 3 items.

=== ITEM id=529b8404ffb3efeb ===
Gold sentences and facts:
Sentence 0: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August 2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July 15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth commission to be bilateral.
  Fact 0.0: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission.
  Fact 0.1: The Indonesia–Timor Leste Commission on Truth and Friendship was established jointly by the governments of Indonesia and East Timor.
  Fact 0.2: The commission was established in August 2005.
  Fact 0.3: The commission was officially created to investigate acts of violence that occurred around the 1999 independence referendum held in East Timor.
  Fact 0.4: The commission sought to find the 'conclusive truth' behind those events.
  Fact 0.5: The commission held private hearings and document reviews.
  Fact 0.6: The commission handed in its final report on July 15, 2008.
  Fact 0.7: The commission gave its final report to the presidents of both nations.
  Fact 0.8: The final report was fully endorsed by Indonesian President Susilo Bambang Yudhoyono.
  Fact 0.9: The final report provided the first acknowledgement by the government of Indonesia of human rights violations committed by state institutions in Timor.
  Fact 0.10: The commission is notable for being the first modern truth commission to be bilateral.
Sentence 1: Jenggawah District is a district in southern Jember Regency, Indonesia which has a small hill in the center of district.
  Fact 1.0: Jenggawah District is a district in southern Jember Regency, Indonesia.
  Fact 1.1: Jenggawah District has a small hill in the center of the district.
Sentence 2: Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto: Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:`` Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October 1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 / sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,479 (148th) GDP (nominal) 2014 estimate Total $2.498 billion Per capita $3,330 HDI (2015) 0.605 medium 133rd Currency United States Dollar (USD) Time zone (UTC + 9) Drives on the left Calling code + 670 ISO 3166 code TL Internet TLD. tl Website timor-leste.gov.tl Fifteen further ``national languages ''are recognised by the Constitution. Centavo coins also used.. tp has been phased out.
  Fact 2.0: The Democratic Republic of Timor-Leste's Tetum name is Repúblika Demokrátika Timór Lorosa'e.
  Fact 2.1: The Democratic Republic of Timor-Leste's Portuguese name is República Democrática de Timor-Leste.
  Fact 2.2: The motto is Unidade, Acção, Progresso (Portuguese) or Unidade, Asaun, Progresu (Tetum), meaning 'Unity, Action, Progress' in English.
  Fact 2.3: The anthem is Pátria, meaning 'Fatherland' in English.
  Fact 2.4: The capital and largest city is Dili.
  Fact 2.5: Dili is located at 8°20′S 125°20′E (8.34°S 125.34°E).
  Fact 2.6: The official languages are Tetum and Portuguese.
  Fact 2.7: There are 15 national languages: Atauru, Baikeno, Bekais, Bunak, Fataluku, Galoli, Habun, Idalaka, Kawaimina, Kemak, Makalero, Makasae, Makuva, Mambai, and Tokodede.
  Fact 2.8: In 2010, 96.9% of the religion was Roman Catholic and 3.1% were other religions.
  Fact 2.9: The demonyms are East Timorese, Timorese, and Maubere (informal).
  Fact 2.10: The government is a unitary semi-presidential constitutional republic.
  Fact 2.11: The President is Francisco Guterres.
  Fact 2.12: The Prime Minister is Mari Alkatiri.
  Fact 2.13: The legislature is the National Parliament.
  Fact 2.14: Formation began with Portuguese Timor in the 16th century.
  Fact 2.15: Independence was declared on 28 November 1975.
  Fact 2.16: Timor-Leste was annexed by Indonesia on 17 July 1976.
  Fact 2.17: Timor-Leste was administered by UNTAET from 25 October 1999.
  Fact 2.18: Independence was restored on 20 May 2002.
  Fact 2.19: The total area is 15,410 km² (5,950 sq mi), ranked 154th.
  Fact 2.20: The water percentage of the area is negligible.
  Fact 2.21: The 2015 census population was 1,167,242.
  Fact 2.22: The density is 78 per km² (202.0 per sq mi).
  Fact 2.23: The 2017 estimate of total GDP (PPP) is $4.567 billion.
  Fact 2.24: The 2017 estimate of per capita GDP (PPP) is $5,479, ranked 148th.
  Fact 2.25: The 2014 estimate of total nominal GDP is $2.498 billion.
  Fact 2.26: The 2014 estimate of per capita nominal GDP is $3,330.
  Fact 2.27: The HDI in 2015 was 0.605, medium, ranked 133rd.
  Fact 2.28: The currency is the United States Dollar (USD).
  Fact 2.29: The time zone is UTC+9.
  Fact 2.30: The country drives on the left.
  Fact 2.31: The calling code is +670.
  Fact 2.32: The ISO 3166 code is TL.
  Fact 2.33: The internet TLD is .tl.
  Fact 2.34: The website is timor-leste.gov.tl.
  Fact 2.35: Fifteen further national languages are recognised by the Constitution.
  Fact 2.36: Centavo coins are also used.
  Fact 2.37: .tp has been phased out.

Retrieved items:
<item 1>
President of Sierra Leone
As the head of the executive branch of the Sierra Leone government, the president implements laws passed by parliament. The president has influence, especially
over members of the party of the President in the legislative branch of Parliament. The president constitutionally appoints judges of the Sierra Leone Judicial
branch, including judges of the high court, the court of appeals and the Supreme Court. The president heads a Cabinet of ministers, which must be approved by
the Parliament. The president is the most famous, the most powerful, and the most influential person in the Government of Sierra Leone. The President of Sierra
Leone is addressed as His Excellency. The current President of Sierra Leone is Rt. Brigadier Julius Maada Bio.
</item 1>

<item 2>
Territory of Papua
In 1949, the Territory and the Territory of New Guinea were established in an administrative union by the name of the Territory of Papua and New Guinea. That
administrative union was renamed as Papua New Guinea in 1971. Notwithstanding that it was part of an administrative union, the Territory of Papua at all times
retained a distinct legal status and identity; it was a Possession of the Crown whereas the Territory of New Guinea was initially a League of Nations mandate
territory and subsequently a United Nations trust territory. This important legal and political distinction remained until the advent of the Independent State
of Papua New Guinea in 1975.
</item 2>

<item 3>
Nigeria
The new head of state, Ibrahim Babangida, declared himself president and commander in chief of the armed forces and the ruling Supreme Military Council. He set
1990 as the official deadline for a return to democratic governance. Babangida's tenure was marked by a flurry of political activity: he instituted the
International Monetary Fund's Structural Adjustment Program (SAP) to aid in the repayment of the country's crushing international debt, which most federal
revenue was dedicated to servicing. He enrolled Nigeria in the Organisation of the Islamic Conference, which aggravated religious tensions in the country.
</item 3>

<item 4>
East Timor
34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli
Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese
Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National
Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October
1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 /
sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,
</item 4>

<item 5>
Estanislau da Silva
After Timor Leste achieved independence in 2002, Da Silva was appointed as the country's first Minister for Agriculture, Forestry and Fisheries. On 10 July
2006, he was sworn in as the First Deputy Prime Minister of Timor Leste. He was sworn in as the acting Prime Minister on 19 May 2007 to replace José Ramos-Horta
who had been elected President of the young nation. He left office when Xanana Gusmão was sworn in as Prime Minister on 8 August 2007, following the June 2007
parliamentary election.
</item 5>

<item 6>
Jeffrey Peterson
Philippines Society, a Washington, D.C. based private sector initiative chaired by U.S. Ambassador John Negroponte and former AIG Chairman Maurice "Hank"
Greenberg. A prominent picture of Peterson with Benigno Aquino III, former President of the Philippines, was set at the Malacañang Palace and featured in a 2017
print publication.According to Maricopa County's property records, Peterson owned a residence in the same condominium as Arizona Senator John McCain.
</item 6>

<item 7>
Indonesia–Timor Leste Commission of Truth and Friendship
The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August
2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and
sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July
15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the
government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth
commission to be bilateral.
</item 7>

<item 8>
Marshall Islands
Legislative power lies with the Nitijela. The upper house of Parliament, called the Council of Iroij, is an advisory body comprising twelve tribal chiefs. The
executive branch consists of the President and the Presidential Cabinet, which consists of ten ministers appointed by the President with the approval of the
Nitijela. The twenty-four electoral districts into which the country is divided correspond to the inhabited islands and atolls. There are currently four
political parties in the Marshall Islands: Aelon̄ Kein Ad (AKA), United People's Party (UPP), Kien Eo Am (KEA) and United Democratic Party (UDP). Rule is shared
by the AKA and the UDP. The following senators are in the legislative body:
</item 8>

<item 9>
Kenya
Kenya is a presidential representative democratic republic. The president is both the head of state and head of government, and of a multi-party system.
Executive power is exercised by the government. Legislative power is vested in both the government and the National Assembly and the Senate. The Judiciary is
independent of the executive and the legislature. There was growing concern especially during former president Daniel arap Moi's tenure that the executive was
increasingly meddling with the affairs of the judiciary.Kenya has a high degree of corruption according to Transparency International's Corruption Perception
Index (CPI), a metric which attempts to gauge the prevalence of public sector corruption in various countries. In 2012, the nation placed 139th out of 176 total
countries in the CPI, with a score of 27/100. However, there are several rather significant developments with regards to curbing corruption from the Kenyan
government, for instance, the establishment of a new and independent Ethics and Anti-Corruption Commission (EACC).
</item 9>

<item 10>
Guinea-Bissau
On the evening of 12 April 2012, members of the country's military staged a coup d'état and arrested the interim president and a leading presidential candidate.
Former vice chief of staff, General Mamadu Ture Kuruma, assumed control of the country in the transitional period and started negotiations with opposition
parties.
</item 10>
=== END ITEM id=529b8404ffb3efeb ===

=== ITEM id=9650217a59b149ae ===
Gold sentences and facts:
Sentence 0: He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice. In 1873, he exhibited in Venice: "Né sposo né figlio" and "Scena famigliare". In 1877 at Paris, "Les saltimbanques" and "Les pingeons de Saint Marc". He was active as a painter in Venice. Among his watercolors are "Le rondini", exhibited at 1880 at Turin; "Una calle", exhibited at the 1891 Mostra Triennale of the Brera Academy. In 1881 at Milan, displayed the paintings: "Mercante di ventagli"; "At the Predica", "Half-figure of a Girl"; and "Popolana". In 1883 in Rome, exhibited: "The Lovers". He painted "Love Letter", "Una fuga nel 1700"; and "The Dockside of San Marco". He sent to Paris in 1877-1878, the paintings: "Pigeons of St Mark", "El-Mazrama" (Mouchoir of the Sultan), "Los Saltimbanques", and "A venetian - A Daughter of the People".
  Fact 0.0: He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice.
  Fact 0.1: In 1873, he exhibited in Venice 'Né sposo né figlio' and 'Scena famigliare'.
  Fact 0.2: In 1877 at Paris, he exhibited 'Les saltimbanques' and 'Les pingeons de Saint Marc'.
  Fact 0.3: He was active as a painter in Venice.
  Fact 0.4: Among his watercolors are 'Le rondini', exhibited in 1880 at Turin.
  Fact 0.5: Among his watercolors is 'Una calle', exhibited at the 1891 Mostra Triennale of the Brera Academy.
  Fact 0.6: In 1881 at Milan, he displayed the paintings 'Mercante di ventagli', 'At the Predica', 'Half-figure of a Girl', and 'Popolana'.
  Fact 0.7: In 1883 in Rome, he exhibited 'The Lovers'.
  Fact 0.8: He painted 'Love Letter', 'Una fuga nel 1700', and 'The Dockside of San Marco'.
  Fact 0.9: He sent to Paris in 1877-1878 the paintings 'Pigeons of St Mark', 'El-Mazrama' (Mouchoir of the Sultan), 'Los Saltimbanques', and 'A venetian - A Daughter of the People'.
Sentence 1: The Merchant of Venice is a 16th - century play by William Shakespeare in which a merchant in Venice must default on a large loan provided by an abused Jewish moneylender. It is believed to have been written between 1596 and 1599. Though classified as a comedy in the First Folio and sharing certain aspects with Shakespeare's other romantic comedies, the play is perhaps most remembered for its dramatic scenes, and it is best known for Shylock and the famous ``Hath not a Jew eyes? ''speech. Also notable is Portia's speech about`` the quality of mercy''. Critic Harold Bloom listed it among Shakespeare's great comedies.
  Fact 1.0: The Merchant of Venice is a 16th-century play by William Shakespeare.
  Fact 1.1: In The Merchant of Venice, a merchant in Venice must default on a large loan provided by an abused Jewish moneylender.
  Fact 1.2: The Merchant of Venice is believed to have been written between 1596 and 1599.
  Fact 1.3: The Merchant of Venice is classified as a comedy in the First Folio.
  Fact 1.4: The Merchant of Venice shares certain aspects with Shakespeare's other romantic comedies.
  Fact 1.5: The Merchant of Venice is perhaps most remembered for its dramatic scenes.
  Fact 1.6: The Merchant of Venice is best known for Shylock and the 'Hath not a Jew eyes?' speech.
  Fact 1.7: The Merchant of Venice includes Portia's speech about 'the quality of mercy'.
  Fact 1.8: Critic Harold Bloom listed The Merchant of Venice among Shakespeare's great comedies.
Sentence 2: Al gran sole carico d'amore ("In the Bright Sunshine Heavy with Love") is an opera (designated as an 'azione scenica') with music by Luigi Nono, based mainly on plays by Bertolt Brecht, but also incorporating texts of Fidel Castro, Che Guevara, Karl Marx, and Vladimir Lenin. Nono himself and Yuri Lyubimov wrote the libretto. It premiered at the Teatro alla Scala on 4 April 1975, conducted by Claudio Abbado. Lyubimov directed the original production. The UK premiere was at the 32nd Edinburgh Festival in 1978. In addition to vocal soloists, chorus and orchestra, the work incorporates taped sounds. This work is a product of Nono's strong political activism through the mid-1970s.
  Fact 2.0: Al gran sole carico d'amore ('In the Bright Sunshine Heavy with Love') is an opera designated as an 'azione scenica'.
  Fact 2.1: Al gran sole carico d'amore has music by Luigi Nono.
  Fact 2.2: Al gran sole carico d'amore is based mainly on plays by Bertolt Brecht.
  Fact 2.3: Al gran sole carico d'amore incorporates texts of Fidel Castro, Che Guevara, Karl Marx, and Vladimir Lenin.
  Fact 2.4: Nono himself and Yuri Lyubimov wrote the libretto of Al gran sole carico d'amore.
  Fact 2.5: Al gran sole carico d'amore premiered at the Teatro alla Scala on 4 April 1975.
  Fact 2.6: The premiere of Al gran sole carico d'amore was conducted by Claudio Abbado.
  Fact 2.7: Lyubimov directed the original production of Al gran sole carico d'amore.
  Fact 2.8: The UK premiere of Al gran sole carico d'amore was at the 32nd Edinburgh Festival in 1978.
  Fact 2.9: In addition to vocal soloists, chorus and orchestra, Al gran sole carico d'amore incorporates taped sounds.
  Fact 2.10: Al gran sole carico d'amore is a product of Nono's strong political activism through the mid-1970s.

Retrieved items:
<item 1>
Alessandro Zezzos
He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice. In 1873, he exhibited in Venice: "Né
sposo né figlio" and "Scena famigliare". In 1877 at Paris, "Les saltimbanques" and "Les pingeons de Saint Marc". He was active as a painter in Venice. Among his
watercolors are "Le rondini", exhibited at 1880 at Turin; "Una calle", exhibited at the 1891 Mostra Triennale of the Brera Academy. In 1881 at Milan, displayed
the paintings: "Mercante di ventagli"; "At the Predica", "Half-figure of a Girl"; and "Popolana". In 1883 in Rome, exhibited: "The Lovers". He painted "Love
Letter", "Una fuga nel 1700"; and "The Dockside of San Marco".
</item 1>

<item 2>
Mezzanotte d'amore
Mezzanotte d'amore (Italian for "Midnight of love") is a 1970 Italian musicarello film directed by Ettore Maria Fizzarotti and starring Al Bano and Romina
Power. It is the sequel of "Il suo nome è Donna Rosa".
</item 2>

<item 3>
Delio Tessa
Delio Tessa (18 November 1886 – 21 September 1939) was an Italian poet from Milan. He is the most renowned writer in the Milanese dialect after Carlo Porta. The
originality of his poetry stands mostly in his expressionism and his satirical (both sad and ironical) way to depict Death. His masterpiece is "L'è el dì di
Mort, alegher!" ("It's the day of the Dead, be happy!", a collection of his lyrics, 1932). Stylistically, he uses massively "enjambements" and parentheticals;
he mixes Milanese dialect (a dialect of Western Lombard language spoken in the city and in the Hinterland) with Italian and foreign languages such as French and
English, making them rhyme, too.
</item 3>

<item 4>
Le pillole di Ercole
When "Le pillole di Ercole" was first released in Italy in 1960 the Committee for the Theatrical Review of the Italian Ministry of Cultural Heritage and
Activities rated it as VM16: not suitable for children under 16. In addition, the committee imposed the modification of the following scenes: 1) the scene in
which Manfredi and Koscina hug each other on the bed will be shortened; 2) the scene in which Manfredi makes a house call to Valerie (reel 4); 3) the lines in
which De Sica says "...I know, when I am with a woman..." until "...a hay barn" must be deleted. Document N° 32710 signed on 3 September 1960 by Minister Renzo
Helfer.
</item 4>

<item 5>
Alessandro Zezzos
He sent to Paris in 1877-1878, the paintings: "Pigeons of St Mark", "El-Mazrama" (Mouchoir of the Sultan), "Los Saltimbanques", and "A venetian - A Daughter of
the People".
</item 5>

<item 6>
The Merchant of Venice
The Merchant of Venice is a 16th - century play by William Shakespeare in which a merchant in Venice must default on a large loan provided by an abused Jewish
moneylender. It is believed to have been written between 1596 and 1599. Though classified as a comedy in the First Folio and sharing certain aspects with
Shakespeare's other romantic comedies, the play is perhaps most remembered for its dramatic scenes, and it is best known for Shylock and the famous ``Hath not a
Jew eyes? ''speech. Also notable is Portia's speech about`` the quality of mercy''. Critic Harold Bloom listed it among Shakespeare's great comedies.
</item 6>

<item 7>
Song of Songs
The Song offers no clue to its author or to the date, place, or circumstances of its composition. The superscription states that it is ``Solomon's '', but even
if this is meant to identify the author, it can not be read as strictly as a similar modern statement. The most reliable evidence for its date is its language:
Aramaic gradually replaced Hebrew after the end of the Babylonian exile in the late 6th century BCE, and the evidence of vocabulary, morphology, idiom and
syntax clearly points to a late date, centuries after King Solomon to whom it is traditionally attributed. It has parallels with Mesopotamian and Egyptian love
poetry from the first half of the 1st millennium, and with the pastoral idylls of Theocritus, a Greek poet who wrote in the first half of the 3rd century; as a
result of these conflicting signs, speculation ranges from the 10th to the 2nd centuries BCE, with the language supporting a date around the 3rd century.
</item 7>

<item 8>
Luigi Romanelli
He wrote tens of librettos, most of them for operas to be performed at La Scala in Milan. In the same city he was professor of declamation at the conservatory.
</item 8>

<item 9>
Giovanni Gioseffo dal Sole
Giovanni Gioseffo dal Sole (10 December 1654 – 22 July 1719) was an Italian painter and engraver from Bologna, active in the late-Baroque period. Upon the death
of Carlo Cignani, Gioseffo dal Sole became among the most prominent painters in Bologna, described as the "Guido Moderno".
</item 9>

<item 10>
Late Middle Ages
The main representatives of the new style, often referred to as ars nova as opposed to the ars antiqua, were the composers Philippe de Vitry and Guillaume de
Machaut. In Italy, where the Provençal troubadours had also found refuge, the corresponding period goes under the name of trecento, and the leading composers
were Giovanni da Cascia, Jacopo da Bologna and Francesco Landini. Prominent reformer of Orthodox Church music from the first half of 14th century was John
Kukuzelis; he also introduced a system of notation widely used in the Balkans in the following centuries.
</item 10>

<item 11>
Mandolin
Antonio Vivaldi composed a mandolin concerto (Concerto in C major Op.3 6) and two concertos for two mandolins and orchestra. Wolfgang Amadeus Mozart placed it
in his 1787 work Don Giovanni and Beethoven created four variations of it. Antonio Maria Bononcini composed La conquista delle Spagne di Scipione Africano il
giovane in 1707 and George Frideric Handel composed Alexander Balus in 1748. Others include Giovani Battista Gervasio (Sonata in D major for Mandolin and Basso
Continuo), Giuseppe Giuliano (Sonata in D major for Mandolin and Basso Continuo), Emanuele Barbella (Sonata in D major for Mandolin and Basso Continuo),
Domenico Scarlatti (Sonata n.54 (K.89) in D minor for Mandolin and Basso Continuo), and Addiego Guerra (Sonata in G major for Mandolin and Basso Continuo).
</item 11>

<item 12>
La Silvia
La Silvia (RV 734) is an "dramma pastorale per musica" in three acts by Antonio Vivaldi to an Italian libretto by Enrico Bissari. It was first performed on 28
August 1721 at the Teatro Regio Ducale in Milan on the occasion of the birthday celebrations of the Austrian Empress Elisabeth Christine, wife of Emperor
Charles VI of Austria.
</item 12>

<item 13>
Giovanni Cifolelli
Giovanni Cifolelli was an Italian mandolin virtuoso and dramatic composer whose date and place of birth are unknown. In 1764 he made his appearance in Paris as
a mandolin virtuoso and was highly esteemed, both as a performer and teacher. He published his "Method for the mandolin" while residing in Paris, which met with
great success throughout France, being the most popular of its period.
</item 13>

<item 14>
Giuseppe Demachi
Giuseppe Demachi (9 June 1732 – 1791 or after) was a composer born in Alessandria, Italy. He served as a leading violinist in the city of his birth and later in
the city of Geneva with the Concerto di Ginevra of the Societé de Musique. He also served in the employ of one Count Sannazzaro in the 1760s and 1770s at Casale
Monferrato. Not much is known about his life or death. Other than the records of his birth in 1732, his next known appearance in history is in 1763 when he was
listed as playing in Alessandria's orchestra. After 1777 he again falls into obscurity until his last verifiable appearance during some concerts in London in
1791. The date of his death is not known, but is believed to have been shortly after his performances in London.
</item 14>

<item 15>
Griselda (A. Scarlatti)
Griselda is an opera seria in three acts by the Italian composer Alessandro Scarlatti, the last of Scarlatti’s operas to survive completely today. The libretto
is by Apostolo Zeno, with revisions by an anonymous author. Zeno wrote his work in 1701 and it had already been set by Pollarolo and Antonio Maria Bononcini
(Albinoni, Giovanni Bononcini and Vivaldi would later produce versions). It is based on the story of Patient Griselda from Boccaccio's "Decameron". Scarlatti's
opera was first performed at the Teatro Capranica, Rome in January, 1721 with an all-male cast (five castratos and a tenor).
</item 15>

<item 16>
Artaserse (Vinci)
Artaserse is an opera ("dramma per musica") in three acts composed by Leonardo Vinci to an Italian libretto by Metastasio. This was the first of many musical
settings of arguably Metastasio's most popular libretto, and Vinci and Metastasio were known to have collaborated closely for the world premiere of the opera in
Rome. This was the last opera Vinci composed before his death, and also considered to be his masterpiece, and is known among baroque opera enthusiasts for its
florid vocal lines and taxing tessituras. It premiered during the carnival season on 4 February 1730 at the Teatro delle Dame in Rome. As women were banned from
the opera stage in Rome in the 18th century, all the female roles in the original production were taken up by castrati. However, subsequent 18th-century
productions outside Rome included women in the cast.
</item 16>

<item 17>
Paris
Romantic-era composers (in Paris) include Hector Berlioz (La Symphonie fantastique), Charles Gounod (Faust), Camille Saint-Saëns (Samson et Delilah), Léo
Delibes (Lakmé) and Jules Massenet (Thaïs), among others. Georges Bizet's Carmen premiered 3 March 1875. Carmen has since become one of the most popular and
frequently-performed operas in the classical canon; Impressionist composers Claude Debussy ((La Mer) and Maurice Ravel (Boléro) also made significant
contributions to piano (Clair de lune, Miroirs), orchestra, opera (Palléas et Mélisande), and other musical forms. Foreign-born composers have made their homes
in Paris and have made significant contributions both with their works and their influence. They include Frédéric Chopin (Poland), Franz Liszt (Hungary),
Jacques Offenbach (Germany), and Igor Stravinsky (Russia).
</item 17>

<item 18>
Al gran sole carico d'amore
Al gran sole carico d'amore ("In the Bright Sunshine Heavy with Love") is an opera (designated as an 'azione scenica') with music by Luigi Nono, based mainly on
plays by Bertolt Brecht, but also incorporating texts of Fidel Castro, Che Guevara, Karl Marx, and Vladimir Lenin. Nono himself and Yuri Lyubimov wrote the
libretto. It premiered at the Teatro alla Scala on 4 April 1975, conducted by Claudio Abbado. Lyubimov directed the original production. The UK premiere was at
the 32nd Edinburgh Festival in 1978. In addition to vocal soloists, chorus and orchestra, the work incorporates taped sounds. This work is a product of Nono's
strong political activism through the mid-1970s.
</item 18>

<item 19>
Orlando furioso (Vivaldi, 1714)
Orlando furioso RV 819 (, Teatro San Angelo, Venice 1714) is a three-act opera surviving in manuscript in Antonio Vivaldi's personal library, only partly
related to his better known Orlando furioso (RV 728) of 1727. It is a recomposition of an "Orlando furioso" written by Giovanni Alberto Ristori which had been
very successfully staged by Vivaldi and his father's "impresa" in 1713, and whose music survives in a few fragments retained in the score of RV 819. Therefore,
Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number, but catalogued it as RV Anh. 84. The libretto was by Grazio Braccioli.
</item 19>

<item 20>
The House of Smiles
The House of Smiles () is a 1991 Italian film directed by Marco Ferreri. It depicts a romance between an old man and an old woman inside a care home.
</item 20>
=== END ITEM id=9650217a59b149ae ===

=== ITEM id=8927e269c3d315bc ===
Gold sentences and facts:
Sentence 0: Frost at Christmas (1984) is the first of the series of novels written by R. D. Wingfield, the creator of the character Detective Inspector Jack Frost, who is more famously known in the television series "A Touch of Frost", where the character is played by Sir David Jason. This novel was adapted into the TV episode 'Care and Protection', which was also the first in the series.
  Fact 0.0: Frost at Christmas (1984) is the first of the series of novels written by R. D. Wingfield.
  Fact 0.1: R. D. Wingfield created the character Detective Inspector Jack Frost.
  Fact 0.2: Jack Frost is more famously known in the television series 'A Touch of Frost'.
  Fact 0.3: In the television series 'A Touch of Frost', the character Jack Frost is played by Sir David Jason.
  Fact 0.4: The Frost at Christmas novel was adapted into the TV episode 'Care and Protection'.
  Fact 0.5: 'Care and Protection' was the first episode in the series.
Sentence 1: The film stars Tim Allen returning as Scott Calvin / Santa Claus and Martin Short as Jack Frost. Allen and Short had previously worked together in the 1997 Disney comedy feature film, Jungle 2 Jungle. Most of the supporting actors from the first two films reprise their roles, with the exception of David Krumholtz, who played Bernard the Arch - elf. As a result of his absence, Curtis (played by Spencer Breslin), who was previously the Assistant Head Elf, has now been promoted to Bernard's former position. Like the previous film, this film was shot in the Canadian cities of Vancouver and Calgary. This was Peter Boyle's final film to be released before he died from cancer one month after its release. (The 2008 film All Roads Lead Home would be released posthumously.)
  Fact 1.0: The film stars Tim Allen returning as Scott Calvin / Santa Claus.
  Fact 1.1: The film stars Martin Short as Jack Frost.
  Fact 1.2: Allen and Short had previously worked together in the 1997 Disney comedy feature film Jungle 2 Jungle.
  Fact 1.3: Most of the supporting actors from the first two films reprise their roles.
  Fact 1.4: David Krumholtz is the exception to the supporting actors reprising their roles.
  Fact 1.5: David Krumholtz played Bernard the Arch-elf and is absent from this film.
  Fact 1.6: Curtis, played by Spencer Breslin, was previously the Assistant Head Elf.
  Fact 1.7: Curtis has been promoted to Bernard's former position.
  Fact 1.8: Like the previous film, this film was shot in the Canadian cities of Vancouver and Calgary.
  Fact 1.9: This was Peter Boyle's final film to be released before he died from cancer one month after its release.
  Fact 1.10: The 2008 film All Roads Lead Home would be released posthumously.

Retrieved items:
<item 1>
Frost at Christmas
Frost at Christmas (1984) is the first of the series of novels written by R. D. Wingfield, the creator of the character Detective Inspector Jack Frost, who is
more famously known in the television series "A Touch of Frost", where the character is played by Sir David Jason. This novel was adapted into the TV episode
'Care and Protection', which was also the first in the series.
</item 1>

<item 2>
David Krumholtz
David Krumholtz (born May 15, 1978) is an American actor. He played Charlie Eppes in the CBS drama series Numb3rs. He also played Seth Goldstein in the Harold &
Kumar film series and Bernard the Elf in the Santa Clause film series.
</item 2>

<item 3>
The Santa Clause 2
Released on November 1, 2002, the film received mixed reviews from critics and grossed $172 million worldwide on a $65 million budget. It was followed by
another sequel, The Santa Clause 3: The Escape Clause, released in 2006.
</item 3>

<item 4>
Miracle on 34th Street
Maureen O'Hara as Doris Walker John Payne as Frederick M. ``Fred ''Gailey Edmund Gwenn as Kris Kringle Gene Lockhart as The Hon. Henry X. Harper Natalie Wood as
Susan Walker Porter Hall as Granville Sawyer William Frawley as Charlie Halloran Jerome Cowan as District Attorney Thomas Mara Philip Tonge as Julian
Shellhammer
</item 4>

<item 5>
The Spirit of Christmas (short film)
Spirit of Christmas is the name of two different animated short films made by Trey Parker and Matt Stone. They are precursors to the animated series "South
Park". To differentiate the two, they are often referred to as Jesus vs. Frosty (1992) and Jesus vs. Santa (1995).
</item 5>

<item 6>
A Touch of Frost
The series stars David Jason as Detective Inspector William Edward ``Jack ''Frost, an experienced and dedicated detective who frequently clashes with his
superiors. In his cases, Frost is usually assisted by a variety of different detective sergeants or constables, with each bringing a different slant to the
particular case. Comic relief is provided by Frost's interactions with the bureaucratically - minded Superintendent Norman`` Horn - rimmed Harry'' Mullett,
played by Bruce Alexander.
</item 6>

<item 7>
The Santa Clause
The Santa Clause is a 1994 American Christmas fantasy family comedy film directed by John Pasquin. The first film in the Santa Clause film series, it stars Tim
Allen as Scott Calvin, an ordinary man who accidentally causes Santa Claus to fall from his roof on Christmas Eve. When he and his young son, Charlie, finish
St. Nick's trip and deliveries, they go to the North Pole where Scott learns that he must become the new Santa and convince those he loves that he is indeed
Father Christmas.
</item 7>

<item 8>
Santa Claus Is Comin' to Town (film)
Santa Claus Is Comin 'to Town is a 1970 Christmas stop motion animated television special produced by Rankin / Bass Productions. The film stars Fred Astaire as
the narrator S.D. Kluger, Mickey Rooney as Kris Kringle / Santa Claus, Keenan Wynn as the Winter Warlock, and Paul Frees in various roles. The film tells the
story of how Santa Claus and several Claus - related Christmas traditions came to be. It is based on the hit Christmas song Santa Claus Is Comin' to Town, which
was introduced on radio by Eddie Cantor in 1934, and the story of Saint Nicholas.
</item 8>

<item 9>
A Touch of Frost
A Touch of Frost is a television detective series produced by Yorkshire Television (later ITV Studios) for ITV from 6 December 1992 until 5 April 2010,
initially based on the Frost novels by R.D. Wingfield. Writing credit for the three episodes in the first 1992 series went to Richard Harris.
</item 9>

<item 10>
The Santa Clause 3: The Escape Clause
The film stars Tim Allen returning as Scott Calvin / Santa Claus and Martin Short as Jack Frost. Allen and Short had previously worked together in the 1997
Disney comedy feature film, Jungle 2 Jungle. Most of the supporting actors from the first two films reprise their roles, with the exception of David Krumholtz,
who played Bernard the Arch - elf. As a result of his absence, Curtis (played by Spencer Breslin), who was previously the Assistant Head Elf, has now been
promoted to Bernard's former position. Like the previous film, this film was shot in the Canadian cities of Vancouver and Calgary. This was Peter Boyle's final
film to be released before he died from cancer one month after its release. (The 2008 film All Roads Lead Home would be released posthumously.)
</item 10>
=== END ITEM id=8927e269c3d315bc ===
