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

This file has 1 items.

=== ITEM id=bffa451fd92e046c ===
Gold sentences and facts:
Sentence 0: Western Catalan comprises the two dialects of Northwestern Catalan and Valencian; the Eastern block comprises four dialects: Central Catalan, Balearic, Rossellonese, and Alguerese. Each dialect can be further subdivided in several subdialects.
  Fact 0.0: Western Catalan comprises two dialects: Northwestern Catalan and Valencian.
  Fact 0.1: The Eastern block comprises four dialects.
  Fact 0.2: The four Eastern block dialects are Central Catalan, Balearic, Rossellonese, and Alguerese.
  Fact 0.3: Each dialect can be further subdivided into several subdialects.
Sentence 1: In Majorcan, unstressed vowels reduce to four: /a e ɛ/ follow the Eastern Catalan reduction pattern; however /o ɔ/ reduce to [o], with /u/ remaining distinct, as in Western Catalan.
  Fact 1.0: In Majorcan, unstressed vowels reduce to four.
  Fact 1.1: In Majorcan, the vowels /a e ɛ/ follow the Eastern Catalan reduction pattern.
  Fact 1.2: In Majorcan, the vowels /o ɔ/ reduce to [o].
  Fact 1.3: In Majorcan, the vowel /u/ remains distinct.
  Fact 1.4: The distinct /u/ in Majorcan is as in Western Catalan.

Retrieved items:
<item 1>
Armenian Wikipedia
The Armenian language used is mainly the Eastern Armenian dialect. However, the Armenian Wikipedia is inclusive, and also contains articles of interest in the
Western Armenian dialect, which is predominantly spoken in the Armenian Diaspora.
</item 1>

<item 2>
El Clásico
El Clásico Team kits Locale Spain Teams Barcelona Real Madrid Latest meeting Real Madrid 2 -- 0 Barcelona Supercopa de España (16 August 2017) Next meeting Real
Madrid v Barcelona La Liga (23 December 2017) Stadiums Camp Nou (Barcelona) Santiago Bernabéu (Real Madrid) Statistics Meetings total Competitive matches: 235
Exhibition matches: 34 Total matches: 269 Most wins Competitive matches: Real Madrid (95) Exhibition matches: Barcelona (20) Total matches: Barcelona (111) Most
player appearances Manolo Sanchís (43) Top scorer Lionel Messi (25) Largest victory Real Madrid 11 -- 1 Barcelona Copa del Rey (19 June 1943)
</item 2>

<item 3>
Hokkien
Xiamen dialect, sometimes known as Amoy, is the main dialect spoken in the Chinese city of Xiamen and its surrounding regions of Tong'an and Xiang'an, both of
which are now included in the Greater Xiamen area. This dialect developed in the late Ming dynasty when Xiamen was increasingly taking over Quanzhou's position
as the main port of trade in southeastern China. Quanzhou traders began travelling southwards to Xiamen to carry on their businesses while Zhangzhou peasants
began traveling northwards to Xiamen in search of job opportunities. It is at this time when a need for a common language arose. The Quanzhou and Zhangzhou
varieties are similar in many ways (as can be seen from the common place of Henan Luoyang where they originated), but due to differences in accents,
communication can be a problem. Quanzhou businessmen considered their speech to be the prestige accent and considered Zhangzhou's to be a village dialect. Over
the centuries, dialect leveling occurred and the two speeches mixed to produce the Amoy dialect.
</item 3>

<item 4>
Valencia
Valencia has experienced a surge in its cultural development during the last thirty years, exemplified by exhibitions and performances at such iconic
institutions as the Palau de la Música, the Palacio de Congresos, the Metro, the City of Arts and Sciences (Ciutat de les Arts i les Ciències), the Valencian
Museum of Enlightenment and Modernity (Museo Valenciano de la Ilustracion y la Modernidad), and the Institute of Modern Art (Instituto Valenciano de Arte
Moderno). The various productions of Santiago Calatrava, a renowned structural engineer, architect, and sculptor and of the architect Félix Candela have
contributed to Valencia's international reputation. These public works and the ongoing rehabilitation of the Old City (Ciutat Vella) have helped improve the
city's livability and tourism is continually increasing.
</item 4>

<item 5>
Guam
Post-European-contact Chamorro culture is a combination of American, Spanish, Filipino, other Micronesian Islander and Mexican traditions, with few remaining
indigenous pre-Hispanic customs. These influences are manifested in the local language, music, dance, sea navigation, cuisine, fishing, games (such as batu,
chonka, estuleks, and bayogu), songs and fashion. During Spanish colonial rule (1668–1898) the majority of the population was converted to Roman Catholicism and
religious festivities such as Easter and Christmas became widespread. Post-contact Chamorro cuisine is largely based on corn, and includes tortillas, tamales,
atole and chilaquiles, which are a clear influence from Spanish trade between Mesoamerica and Asia. The modern Chamorro language is a Malayo-Polynesian language
with much Spanish and Filipino influence. Many Chamorros also have Spanish surnames because of their conversion to Roman Catholic Christianity and the adoption
of names from the Catálogo alfabético de apellidos, a phenomenon also common to the Philippines.
</item 5>

<item 6>
Dialect
The Sardinian language is considered to be its own Romance language family, separate not only from standard Italian but also the wider Italo-Dalmatian family,
and it includes the Campidanese Sardinian and Logudorese Sardinian variants. However, Gallurese, Sassarese, and Corsican are also spoken in Sardinia, and these
languages are considered closely related or derived from the Italian Tuscan language and thus are Italo-Dalmatian languages. Furthermore, the Gallo-Romance
language of Ligurian and the Catalan Algherese dialect are also spoken in Sardinia.
</item 6>

<item 7>
Bordalba
Bordalba is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 92
inhabitants.
</item 7>

<item 8>
Armenians
Within the diasporan Armenian community, there is an unofficial classification of the different kinds of Armenians. For example, Armenians who originate from
Iran are referred to as Parskahay (Պարսկահայ), while Armenians from Lebanon are usually referred to as Lipananahay (Լիբանանահայ). Armenians of the Diaspora are
the primary speakers of the Western dialect of the Armenian language. This dialect has considerable differences with Eastern Armenian, but speakers of either of
the two variations can usually understand each other. Eastern Armenian in the diaspora is primarily spoken in Iran and European countries such as Ukraine,
Russia, and Georgia (where they form a majority in the Samtskhe-Javakheti province). In diverse communities (such as in Canada and the U.S.) where many
different kinds of Armenians live together, there is a tendency for the different groups to cluster together.
</item 8>

<item 9>
Korean language
The Korean language (South Korean: 한국어 / 韓國語 Hangugeo; North Korean: 조선말 / 朝鮮말 Chosŏnmal) is an East Asian language spoken by about 80 million people. It is a
member of the Koreanic language family and is the official and national language of both Koreas: North Korea and South Korea, with different standardized
official forms used in each territory. It is also one of the two official languages in the Yanbian Korean Autonomous Prefecture and Changbai Korean Autonomous
County of Jilin province, China. Historical and modern linguists classify Korean as a language isolate; however, it does have a few extinct relatives, which
together with Korean itself and the Jeju language (spoken in the Jeju Province and considered somewhat distinct) form the Koreanic language family. This implies
that Korean is not an isolate, but a member of a micro-family. The idea that Korean belongs to the controversial Altaic language family is discredited in
academic research. Korean is now often included in Paleosiberian, a group of ancient languages in Northeast Asia.
</item 9>

<item 10>
Languages of Italy
There are approximately 34 living spoken languages and related dialects in Italy, most of which are indigenous evolutions of Vulgar Latin, and thus are
classified as Romance languages. Although they are sometimes referred to as regional languages, there is no uniformity within any Italian region, and speakers
from one locale within a region are typically very aware of features that distinguish their local language from the speech of other places nearby. The official
and most widely spoken language is Italian, a descendant of Tuscan.
</item 10>

<item 11>
Canyelles (Barcelona Metro)
Canyelles () is a Barcelona Metro station, named after the nearby Canyelles neighbourhood, in the Nou Barris district of the city of Barcelona. The station is
served by line L3.
</item 11>

<item 12>
Crown of Aragon
Crown of Aragon Corona d'Aragón (Aragonese) Corona d'Aragó (Catalan) Corona Aragonum (Latin) Corona de Aragón (Spanish) Aragoiko koroa (Basque) Composite
monarchy, confederation of kingdoms, or individual polities ruled by one king 1162 -- 1716 Standard Coat of arms Territories subject to the Crown of Aragon in
1441 Capital see Capital below Languages Official languages: Aragonese, Catalan, Latin Minority languages: Occitan, Sardinian, Corsican, Neapolitan, Sicilian,
Castilian, Basque, Greek, Maltese, Andalusian Arabic, Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism,
</item 12>

<item 13>
Czech language
Around the sixth century AD, a tribe of Slavs arrived in a portion of Central Europe. According to legend they were led by a hero named Čech, from whom the word
"Czech" derives. The ninth century brought the state of Great Moravia, whose first ruler (Rastislav of Moravia) invited Byzantine ruler Michael III to send
missionaries in an attempt to reduce the influence of East Francia on religious and political life in his country. These missionaries, Constantine and
Methodius, helped to convert the Czechs from traditional Slavic paganism to Christianity and established a church system. They also brought the Glagolitic
alphabet to the West Slavs, whose language was previously unwritten. This language, later known as Proto-Czech, was beginning to separate from its fellow West
Slavic hatchlings Proto-Slovak, Proto-Polish and Proto-Sorbian. Among other features, Proto-Czech was marked by its ephemeral use of the voiced velar fricative
consonant (/ɣ/) and consistent stress on the first syllable.
</item 13>

<item 14>
Zhejiang
Zhejiang is mountainous and has therefore fostered the development of many distinct local cultures. Linguistically speaking, Zhejiang is extremely diverse. Most
inhabitants of Zhejiang speak Wu, but the Wu dialects are very diverse, especially in the south, where one valley may speak a dialect completely unintelligible
to the next valley a few kilometers away. Other varieties of Chinese are spoken as well, mostly along the borders; Mandarin and Huizhou dialects are spoken on
the border with Anhui, while Min dialects are spoken on the border with Fujian. (See Hangzhou dialect, Shaoxing dialect, Ningbo dialect, Wenzhou dialect,
Taizhou dialect, Jinhua dialect, and Quzhou dialect for more information).
</item 14>

<item 15>
Serbo-Croatian
Like most Slavic languages, there are mostly three genders for nouns: masculine, feminine, and neuter, a distinction which is still present even in the plural
(unlike Russian and, in part, the Čakavian dialect). They also have two numbers: singular and plural. However, some consider there to be three numbers (paucal
or dual, too), since (still preserved in closely related Slovene) after two (dva, dvije/dve), three (tri) and four (četiri), and all numbers ending in them
(e.g. twenty-two, ninety-three, one hundred four) the genitive singular is used, and after all other numbers five (pet) and up, the genitive plural is used.
(The number one [jedan] is treated as an adjective.) Adjectives are placed in front of the noun they modify and must agree in both case and number with it.
</item 15>

<item 16>
El Clásico
El Clásico Team kits -- Real Madrid in white, Barcelona in blue and red Locale Spain Teams Barcelona Real Madrid Latest meeting Barcelona 5 -- 1 Real Madrid La
Liga (28 October 2018) Next meeting Real Madrid v. Barcelona La Liga (3 March 2019) Stadiums Camp Nou (Barcelona) Santiago Bernabéu (Real Madrid) Statistics
Meetings total Competitive matches: 238 Exhibition matches: 34 Total matches: 272 Most wins Competitive matches: Real Madrid (95) Exhibition matches: Barcelona
(20) Total matches: Barcelona (113) Most player appearances Manolo Sanchís (43) Top scorer Lionel Messi (26) Largest victory Real Madrid 11 -- 1 Barcelona Copa
del Rey (19 June 1943)
</item 16>

<item 17>
Zona Universitària station
Zona Universitària is a station in the Barcelona Metro and Trambaix networks, in the Les Corts district of Barcelona. It is currently the western terminus of
metro line L3 and L9. Also it's served by tram lines T1, T2 and T3. It is named after the Universitat de Barcelona campus of the same name.
</item 17>

<item 18>
Chukotkan languages
Chukotkan (Chukotian, Chukotic) is a dialect cluster that forms one branch of the Chukotko-Kamchatkan language family. It is spoken in two autonomous regions at
the extreme northeast of Russia, bounded on the east by the Pacific and on the north by the Arctic.
</item 18>

<item 19>
Catalan language
Valencian is classified as a Western dialect, along with the northwestern varieties spoken in Western Catalonia (provinces of Lleida and the western half of
Tarragona). The various forms of Catalan and Valencian are mutually intelligible (ranging from 90% to 95%)
</item 19>

<item 20>
Museu d'Art Jaume Morera
The Museu d'Art Jaume Morera (Jaume Morera Art Museum) is a museum in Lleida (Catalonia) created by the Diputació de Lleida and the Lleida City Council ("La
Paeria") with the collaboration of the painter Jaume Morera i Galícia. It is the museum of modern and contemporary art of the city of Lleida. Today is
municipally owned and receives financial support from the "Diputació de Lleida" and the Department of Culture of the Generalitat of Catalonia. Its entrance is
free.
</item 20>

<item 21>
Dutch language
In the United States, an almost extinct dialect of Dutch, Jersey Dutch, spoken by descendants of 17th-century Dutch settlers in Bergen and Passaic counties, was
still spoken as late as 1921. Other Dutch-based creole languages once spoken in the Americas include Mohawk Dutch (in Albany, New York), Berbice (in Guyana),
Skepi (in Essequibo, Guyana) and Negerhollands (in the United States Virgin Islands). Pennsylvania Dutch is not a member of the set of Dutch dialects and is
less misleadingly called Pennsylvania German.
</item 21>

<item 22>
Berdejo
Berdejo is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 66
inhabitants.
</item 22>

<item 23>
FC Barcelona
After the construction was complete there was no further room for expansion at Les Corts. Back-to-back La Liga titles in 1948 and 1949 and the signing of László
Kubala in June 1950, who would later go on to score 196 goals in 256 matches, drew larger crowds to the games. The club began to make plans for a new stadium.
The building of Camp Nou commenced on 28 March 1954, before a crowd of 60,000 Barça fans. The first stone of the future stadium was laid in place under the
auspices of Governor Felipe Acedo Colunga and with the blessing of Archbishop of Barcelona Gregorio Modrego. Construction took three years and ended on 24
September 1957 with a final cost of 288 million pesetas, 336% over budget.
</item 23>

<item 24>
Drassanes (Barcelona Metro)
Drassanes is a Barcelona Metro station located underneath "Portal de la Santa Madrona", just off "La Rambla" in the Ciutat Vella district of Barcelona. It is
named after the nearby "Drassanes Reials de Barcelona", the old shipyards that are now the home of the "Museu Marítim de Barcelona". It is the closest station
to the Port of Barcelona and one of the network's closest stations to the sea, and is served by TMB-operated Barcelona Metro line L3.
</item 24>

<item 25>
Catellus
Catellus () was a legendary king of the Britons, as recounted in Geoffrey of Monmouth's work "Historia Regum Britanniae". According to Geoffrey, he was the son
of King Gerennus and was succeeded by his son, Millus. In some versions of the "Brut y Brenhinedd", a series of Welsh versions of Geoffrey's "Historia",
Catellus is succeeded by his son Coel, who is then succeeded by his own son Porrex II.
</item 25>

<item 26>
San Francisco Bay Area
The ``East Bay ''is the densest region of the Bay Area outside of San Francisco and includes cities and towns in Alameda and Contra Costa counties, centered
around Oakland. As one of the larger subregions, the East Bay includes a variety of enclaves, including the suburban Tri-Valley area and the highly urban
western part of the subregion that runs alongside the bay. The`` Peninsula'' subregion includes the cities and towns on the San Francisco Peninsula, excluding
the titular city of San Francisco. Its eastern half, which runs alongside the Bay, is highly populated while its less populated western coast traces the
coastline of the Pacific Ocean and is known for its open space and hiking trails. Roughly coinciding with the borders of San Mateo county, it also includes the
northwestern Santa Clara county cities of Palo Alto, Mountain View, and Los Altos. The ``South Bay ''includes all of the rest of the cities in Santa Clara
county, centered around San Jose, the largest city in Northern California. It is roughly synonymous with Silicon Valley due to its high concentration of tech
companies, although the industry also has a significant presence in the rest of the Bay Area.
</item 26>

<item 27>
Aleran
Aleran was the Count of Barcelona from 848 to 852. He was also Count of Empúries and Roussillon and Margrave of Septimania together with Isembart from 849 or
850 to 852.
</item 27>

<item 28>
Aspirated consonant
Some forms of Greek before the Koine Greek period are reconstructed as having aspirated stops. The Classical Attic dialect of Ancient Greek had a three-way
distinction in stops like Eastern Armenian: /t tʰ d/. These stops were called ψιλά, δασέα, μέσα "thin, thick, middle" by Koine Greek grammarians.
</item 28>

<item 29>
Josep Vicenç Foix
Josep Vicenç Foix i Mas (; 28 January 1893 in Barcelona – 29 January 1987) was a Catalan poet, writer, and essayist in Catalan. He usually signed his work by
using the abbreviation J.V. Foix.
</item 29>

<item 30>
FC Barcelona
Barcelona is one of three founding members of the Primera División that have never been relegated from the top division, along with Athletic Bilbao and Real
Madrid. In 2009, Barcelona became the first Spanish club to win the continental treble consisting of La Liga, Copa del Rey, and the UEFA Champions League, and
also became the first football club to win six out of six competitions in a single year, completing the sextuple in also winning the Spanish Super Cup, UEFA
Super Cup and FIFA Club World Cup. In 2011, the club became European champions again and won five trophies. This Barcelona team, which reached a record six
consecutive Champions League semi-finals and won 14 trophies in just four years under Pep Guardiola, is considered by some in the sport to be the greatest team
of all time. In June 2015, Barcelona became the first European club in history to achieve the continental treble twice.
</item 30>

<item 31>
Estonian language
The Estonian dialects are divided into two groups – the northern and southern dialects, historically associated with the cities of Tallinn in the north and
Tartu in the south, in addition to a distinct kirderanniku dialect, that of the northeastern coast of Estonia.
</item 31>

<item 32>
Cuevas del Drach
The Caves of Drach (modern Catalan spelling: Coves del Drac [ˈkɔβəz ðəl ˈdɾak]; Spanish: Cuevas del Drach; lit. "Dragon caves") are four great caves that are
located in the island of Majorca, Balearic Islands, Spain, extending to a depth of 25 m and reaching approximately 4 km in length. They are in the municipality
of Manacor, near the locality of Porto Cristo. They were first mentioned in a letter dated 1338. The four caves, called Black Cave, White Cave, Cave of Luis
Salvador, and Cave of the French, are connected to each other.
</item 32>

<item 33>
Josep Domènech i Estapà
His works in Barcelona include the church of Sant Andreu del Palomar (1881, with Pere Falqués), Teatre Poliorama and Reial Acadèmia de les Ciències (1883),
Palau de la Justícia - Palace of Justice courthouse (1887-1908, with Enric Sagnier i Villavecchia), Palau Montaner, now the Delegación del Gobierno Español
(Delegation of the Spanish Government) in Barcelona (1889-1896, with Lluís Domènech i Montaner), the University of Barcelona's Faculty of Medicine (1904),
Modelo prison (1904, with Salvador Vinyals i Sabaté), the Amparo de Santa Lucía / Empar de Santa Llúcia home for the blind, which eventually became the Museu de
la Ciència de Barcelona, now known as CosmoCaixa Barcelona (1904-1909), the Fabra Observatory (1906), Catalana de Gas i electricitat building and water tower
(1908),
</item 33>

<item 34>
Catalan language
Catalan (/ˈkætəlæn/; autonym: català [kətəˈla] or [kataˈla]) is a Romance language named for its origins in Catalonia, in what is northeastern Spain and
adjoining parts of France. It is the national and only official language of Andorra, and a co-official language of the Spanish autonomous communities of
Catalonia, the Balearic Islands, and Valencia (where the language is known as Valencian, and there exist regional standards). It also has semi-official status
in the city of Alghero on the Italian island of Sardinia. It is also spoken with no official recognition in parts of the Spanish autonomous communities of
Aragon (La Franja) and Murcia (Carche), and in the historic French region of Roussillon/Northern Catalonia, roughly equivalent to the department of
Pyrénées-Orientales.
</item 34>

<item 35>
Barizo
Barizo is a fishing town in the northern part of Spain, specifically along the Costa da Morte in the province of A Coruña in the autonomous region of Galicia.
</item 35>

<item 36>
Universitat (Barcelona Metro)
Universitat is a Barcelona Metro station named after Plaça de la Universitat, split between Eixample and Ciutat Vella districts of Barcelona, where the station
is located in. This square holds the historical building of Universitat de Barcelona, celebrated for its neo-gothic style. The station is accessible for
disabled persons since 1995, when Barcelona Metro line 2 opened its platforms. It is served by TMB-operated Barcelona Metro lines L1 and L2.
</item 36>

<item 37>
Urriés
Urriés is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 59
inhabitants.
</item 37>

<item 38>
Catalan language
In Central Catalan, unstressed vowels reduce to three: /a e ɛ/ > [ə]; /o ɔ u/ > [u]; /i/ remains distinct. The other dialects have different vowel reduction
processes (see the section pronunciation of dialects in this article).
</item 38>

<item 39>
Hostafrancs
The Hostafrancs metro station, on Barcelona Metro line L1, is located in the middle of the neighbourhood. The "Plaça d'Espanya", along with the Espanya metro
and railway station, lies on the eastern edge of the neighbourhood. Barcelona's main Sants railway station is just outside the neighbourhood, to the north.
</item 39>

<item 40>
FC Barcelona
On 4 January 2016, Barcelona's transfer ban ended. The same day, they registered 77 players across all categories and ages, and both last summer signings Arda
Turan and Aleix Vidal became eligible to play with the first team. On 10 February, qualifying for the sixth Copa del Rey final in the last eight seasons, Luis
Enrique’s Barcelona broke the club's record of 28 consecutive games unbeaten in all competitions set by Guardiola’s team in the 2010–11 season, with a 1–1 draw
with Valencia in the second leg of the 2015–16 Copa del Rey.
</item 40>

<item 41>
Umayyad Caliphate
The Diwan of Umar, assigning annuities to all Arabs and to the Muslim soldiers of other races, underwent a change in the hands of the Umayyads. The Umayyads
meddled with the register and the recipients regarded pensions as the subsistence allowance even without being in active service. Hisham reformed it and paid
only to those who participated in battle. On the pattern of the Byzantine system the Umayyads reformed their army organization in general and divided it into
five corps: the centre, two wings, vanguards and rearguards, following the same formation while on march or on a battle field. Marwan II (740–50) abandoned the
old division and introduced Kurdus (cohort), a small compact body. The Umayyad troops were divided into three divisions: infantry, cavalry and artillery. Arab
troops were dressed and armed in Greek fashion. The Umayyad cavalry used plain and round saddles. The artillery used arradah (ballista), manjaniq (the mangonel)
and dabbabah or kabsh (the battering ram).
</item 41>

<item 42>
Valencian Marxist Front
Valencian Marxist Front (in Valencian: "Front Marxista Valencià"), an underground communist group in the Valencian Community, Spain, founded in 1954 by youth
active in Lo Rat Penat. It disappeared in 1962, when its members joined either the Valencian Socialist Party or the Communist Party of Spain (later forming the
Communist Party of the Valencian Country).
</item 42>

<item 43>
Southern Europe
There are other language groupings in Southern Europe. Albanian is spoken in Albania, Kosovo, Macedoonia, and parts of Greece. Maltese is a Semitic language
that is the official language of Malta. The Basque language is spoken in the Basque Country, a region in northern Spain and southwestern France.
</item 43>

<item 44>
Russian language
Until the 20th century, the language's spoken form was the language of only the upper noble classes and urban population, as Russian peasants from the
countryside continued to speak in their own dialects. By the mid-20th century, such dialects were forced out with the introduction of the compulsory education
system that was established by the Soviet government. Despite the formalization of Standard Russian, some nonstandard dialectal features (such as fricative [ɣ]
in Southern Russian dialects) are still observed in colloquial speech.
</item 44>

<item 45>
Portugal
Portuguese is the official language of Portugal. Portuguese is a Romance language that originated in what is now Galicia and Northern Portugal, originating from
Galician-Portuguese, which was the common language of the Galician and Portuguese people until the independence of Portugal. Particularly in the North of
Portugal, there are still many similarities between the Galician culture and the Portuguese culture. Galicia is a consultative observer of the Community of
Portuguese Language Countries. According to the Ethnologue of Languages, Portuguese and Spanish have a lexical similarity of 89% - educated speakers of each
language can communicate easily with one another.
</item 45>

<item 46>
Dialect
Modern Nationalism, as developed especially since the French Revolution, has made the distinction between "language" and "dialect" an issue of great political
importance. A group speaking a separate "language" is often seen as having a greater claim to being a separate "people", and thus to be more deserving of its
own independent state, while a group speaking a "dialect" tends to be seen not as "a people" in its own right, but as a sub-group, part of a bigger people,
which must content itself with regional autonomy.[citation needed] The distinction between language and dialect is thus inevitably made at least as much on a
political basis as on a linguistic one, and can lead to great political controversy, or even armed conflict.
</item 46>

<item 47>
Spanish language in the United States
The Spanish language in the United States has forty - five million Hispanic and Latino Americans that speak Spanish as their first, second or heritage language,
and there are six million Spanish language students in the United States, making it the second most spoken language of the United States. With over 50 million
native speakers and second language speakers, the United States now has the second largest Spanish - speaking population in the world after Mexico, although it
is not an official language of the country. Spanish is the most studied foreign language in United States schools and is spoken as a native tongue by 41 million
people, plus an additional 11 million fluent second - language speakers. About half of all American Spanish speakers also assessed themselves as speaking
English ``very well ''in the 2000 U.S. Census. The United States is among the Spanish - speaking countries that has its own Academy of the Spanish Language.
</item 47>

<item 48>
Catalan language
Catalan has inherited the typical vowel system of Vulgar Latin, with seven stressed phonemes: /a ɛ e i ɔ o u/, a common feature in Western Romance, except
Spanish. Balearic has also instances of stressed /ə/. Dialects differ in the different degrees of vowel reduction, and the incidence of the pair /ɛ e/.
</item 48>

<item 49>
FC Barcelona
There is often a fierce rivalry between the two strongest teams in a national league, and this is particularly the case in La Liga, where the game between
Barcelona and Real Madrid is known as El Clásico. From the start of national competitions the clubs were seen as representatives of two rival regions in Spain:
Catalonia and Castile, as well as of the two cities. The rivalry reflects what many regard as the political and cultural tensions felt between Catalans and the
Castilians, seen by one author as a re-enactment of the Spanish Civil War.
</item 49>

<item 50>
Middle Ages
By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
</item 50>

<item 51>
Beijing dialect
The Beijing dialect (simplified Chinese: 北京话; traditional Chinese: 北京話; pinyin: Běijīnghuà), also known as Pekingese, is the prestige dialect of Mandarin spoken
in the urban area of Beijing, China. It is the phonological basis of Standard Chinese, which is the official language in the People's Republic of China and
Republic of China and one of the official languages in Singapore.
</item 51>

<item 52>
Switzerland
Switzerland has four official languages: principally German (63.5% total population share, with foreign residents, in 2013); French (22.5%) in the west; and
Italian (8.1%) in the south. The fourth official language, Romansh (0.5%), is a Romance language spoken locally in the southeastern trilingual canton of
Graubünden, and is designated by Article 4 of the Federal Constitution as a national language along with German, French, and Italian, and in Article 70 as an
official language if the authorities communicate with persons who speak Romansh. However, federal laws and other official acts do not need to be decreed in
Romansh.
</item 52>

<item 53>
Catalan language
In Western Catalan, unstressed vowels reduce to five: /e ɛ/ > [e]; /o ɔ/ > [o]; /a u i/ remain distinct. This reduction pattern, inherited from Proto-Romance,
is also found in Italian and Portuguese. Some Western dialects present further reduction or vowel harmony in some cases.
</item 53>

<item 54>
Somalis
Somali dialects are divided into three main groups: Northern, Benaadir and Maay. Northern Somali (or Northern-Central Somali) forms the basis for Standard
Somali. Benaadir (also known as Coastal Somali) is spoken on the Benadir coast from Adale to south of Merca, including Mogadishu, as well as in the immediate
hinterland. The coastal dialects have additional phonemes which do not exist in Standard Somali. Maay is principally spoken by the Digil and Mirifle (Rahanweyn)
clans in the southern areas of Somalia.
</item 54>

<item 55>
ISO 3166-2:AD
ISO 3166-2:AD is the entry for Andorra in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 55>

<item 56>
Hokkien
Hokkien /hɒˈkiɛn/ (traditional Chinese: 福建話; simplified Chinese: 福建话; pinyin: Fújiànhuà; Pe̍h-ōe-jī: Hok-kiàn oē) or Quanzhang (Quanzhou–Zhangzhou /
Chinchew–Changchew; BP: Zuánziū–Ziāngziū) is a group of mutually intelligible Min Nan Chinese dialects spoken throughout Southeast Asia, Taiwan, and by many
other overseas Chinese. Hokkien originated from a dialect in southern Fujian. It is closely related to the Teochew, though mutual comprehension is difficult,
and is somewhat more distantly related to Hainanese. Besides Hokkien, there are also other Min and Hakka dialects in Fujian province, most of which are not
mutually intelligible with Hokkien.
</item 56>

<item 57>
Urgell (Barcelona Metro)
Urgell is a Barcelona Metro station, named after the "Carrer del Comte d'Urgell", in the Eixample district of the city of Barcelona. The station is served by
line L1.
</item 57>

<item 58>
Catalan language
The morphology of Catalan personal pronouns is complex, specially in unstressed forms, which are numerous (13 distinct forms, compared to 11 in Spanish or 9 in
Italian).  Features include the gender-neutral ho and the great degree of freedom when combining different unstressed pronouns (65 combinations).
</item 58>

<item 59>
Greece
Greece is today relatively homogeneous in linguistic terms, with a large majority of the native population using Greek as their first or only language. Among
the Greek-speaking population, speakers of the distinctive Pontic dialect came to Greece from Asia Minor after the Greek genocide and constitute a sizable
group. The Cappadocian dialect came to Greece due to the genocide as well, but is endangered and is barely spoken now. Indigenous Greek dialects include the
archaic Greek spoken by the Sarakatsani, traditionally transhument mountain shepherds of Greek Macedonia and other parts of Northern Greece. The Tsakonian
language, a distinct Greek language deriving from Doric Greek instead of Ionic Greek, is still spoken in some villages in the southeastern Peloponnese.
</item 59>

<item 60>
Inter Club d'Escaldes
Inter Club d'Escaldes was founded in Escaldes-Engordany in 1991 and being founder member of Primera Divisió in 1995, the Premier League of Andorra. The club was
playing since then in the top flight until April 2015 when the team was relegated after finishing 8th in the regular league. The club returned in Primera
Divisió after two seasons, in May 2017.
</item 60>

<item 61>
El Clásico
The rivalry reflected in El Clásico matches comes about as Real Madrid and Barcelona are the most successful football clubs in Spain. As seen below, Barcelona
leads Real Madrid 94 -- 91 in terms of official overall trophies. While the Inter-Cities Fairs Cup is recognised as the predecessor to the UEFA Cup, it was not
organised by UEFA. Consequently, UEFA does not consider clubs' records in the Fairs Cup to be part of their European record. However, FIFA does view the
competition as a major honour.
</item 61>

<item 62>
Assut de l'Or Bridge
The Assut de l'Or Bridge (Valencian: "Pont de l'Assut de l'Or", Spanish: "Puente de la Presa del Oro") is a white single-pylon cable-stayed bridge in Valencia,
Spain designed by Valencian architect and civil engineer Santiago Calatrava and completed in December 2008. The name "l'Assut de l'Or" is Valencian for "the Dam
of the Gold" and refers to a dam that was located nearby, although locally it is referred to as "El Jamonero" (The Ham Holder) or "Pont de l'Arpa", Spanish:
"Puente del Arpa" (The Harp Bridge). Calatrava called it the Serreria Bridge.
</item 62>

<item 63>
Race (human categorization)
Coop et al. (2009) found "a selected allele that strongly differentiates the French from both the Yoruba and Han could be strongly clinal across Europe, or at
high frequency in Europe and absent elsewhere, or follow any other distribution according to the geographic nature of the selective pressure. However, we see
that the global geographic distributions of these putatively selected alleles are largely determined simply by their frequencies in Yoruba, French and Han
(Figure 3). The global distributions fall into three major geographic patterns that we interpret as non-African sweeps, west Eurasian sweeps and East Asian
sweeps, respectively."
</item 63>

<item 64>
Czech language
Czech, the official language of the Czech Republic (a member of the European Union since 2004), is one of the EU's official languages and the 2012 Eurobarometer
survey found that Czech was the foreign language most often used in Slovakia. Economist Jonathan van Parys collected data on language knowledge in Europe for
the 2012 European Day of Languages. The five countries with the greatest use of Czech were the Czech Republic (98.77 percent), Slovakia (24.86 percent),
Portugal (1.93 percent), Poland (0.98 percent) and Germany (0.47 percent).
</item 64>

<item 65>
Philadelphia
The Philadelphia dialect, which is spread throughout the Delaware Valley and South Jersey, is part of Mid-Atlantic American English, and as such it is identical
in many ways to the Baltimore dialect. Unlike the Baltimore dialect, however, the Philadelphia accent also shares many similarities with the New York accent.
Thanks to over a century of linguistics data collected by researchers at the University of Pennsylvania, the Philadelphia dialect under sociolinguist William
Labov has been one of the best-studied forms of American English.[f]
</item 65>

<item 66>
Treaty of Barcelona (1493)
The Treaty of Barcelona was signed on 19 January 1493 between France and the Crown of Aragon. Based on the terms of the agreement, France returned Roussillon
and Cerdagne to the Crown of Aragon. In return, the Crown of Aragon vowed to maintain neutrality during any French invasions of Italy.
</item 66>

<item 67>
Old English
A later literary standard, dating from the later 10th century, arose under the influence of Bishop Æthelwold of Winchester, and was followed by such writers as
the prolific Ælfric of Eynsham ("the Grammarian"). This form of the language is known as the "Winchester standard", or more commonly as Late West Saxon. It is
considered to represent the "classical" form of Old English. It retained its position of prestige until the time of the Norman Conquest, after which English
ceased for a time to be of importance as a literary language.
</item 67>

<item 68>
Old English
Old English is a West Germanic language, developing out of Ingvaeonic (also known as North Sea Germanic) dialects from the 5th century. It came to be spoken
over most of the territory of the Anglo-Saxon kingdoms which became the Kingdom of England. This included most of present-day England, as well as part of what
is now southeastern Scotland, which for several centuries belonged to the Anglo-Saxon kingdom of Northumbria. Other parts of the island – Wales and most of
Scotland – continued to use Celtic languages, except in the areas of Scandinavian settlements where Old Norse was spoken. Celtic speech also remained
established in certain parts of England: Medieval Cornish was spoken all over Cornwall and in adjacent parts of Devon, while Cumbric survived perhaps to the
12th century in parts of Cumbria, and Welsh may have been spoken on the English side of the Anglo-Welsh border. Norse was also widely spoken in the parts of
England which fell under Danish law.
</item 68>

<item 69>
Canton of Zürich
The canton of Zürich ( ) is a Swiss canton in the northeastern part of the country. With a population of (as of ), it is the most populated canton in the
country.. Its capital is the city of Zürich. The official language is German. The local Swiss German dialect, called "Züritüütsch", is commonly spoken. In
English the name of the canton and its capital is often written without an umlaut.
</item 69>

<item 70>
FC Barcelona
Barcelona Full name Futbol Club Barcelona Nickname (s) Barça or Blaugrana (team) Culés or Barcelonistas (supporters) Blaugranes or Azulgranas (supporters) Short
name FCB Founded 29 November 1899; 117 years ago (1899 - 11 - 29) as Foot - Ball Club Barcelona Ground Camp Nou Ground Capacity 99,354 President Josep Maria
Bartomeu Coach Ernesto Valverde League La Liga 2016 -- 17 La Liga, 2nd Website Club website Home colours Away colours Third colours Current season
</item 70>

<item 71>
Dialect
The situation in Switzerland and Liechtenstein is different from the rest of the German-speaking countries. The Swiss German dialects are the default everyday
language in virtually every situation, whereas standard German is seldom spoken. Some Swiss German speakers perceive standard German to be a foreign language.
</item 71>

<item 72>
Valencia
The third largest city in Spain and the 24th most populous municipality in the European Union, Valencia has a population of 809,267 within its administrative
limits on a land area of 134.6 km2 (52 sq mi). The urban area of Valencia extending beyond the administrative city limits has a population of between 1,561,000
and 1,564,145. 1,705,742 or 2,300,000 or 2,516,818 people live in the Valencia metropolitan area. Between 2007 and 2008 there was a 14% increase in the foreign
born population with the largest numeric increases by country being from Bolivia, Romania and Italy.
</item 72>

<item 73>
Navardún
Navardún is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 54
inhabitants.
</item 73>

<item 74>
Martin of Aragon
Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of
Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and
with him the rule of the House of Barcelona came to an end.
</item 74>

<item 75>
Catalan language
The ascription of Catalan to the Occitano-Romance branch of Gallo-Romance languages is not shared by all linguists and philologists, particularly among Spanish
ones, such as Ramón Menéndez Pidal.
</item 75>

<item 76>
List of territorial entities where German is an official language
Country Population 2014 / 2015 Speakers Notes (native) (second) Germany 81,083,600 74,430,000 (91.8%) 5,600,000 (6.9%) Sole nationwide official language Belgium
11,245,629 73,000 (0.6%) 2,472,746 (22%) De jure nationwide co-official language (majority language only in German speaking community) Austria 8,602,112
7,999,964 (93%) 516,000 (6%) De jure sole nationwide official language Switzerland 8,256,000 5,329,393 (64.6%) 395,000 (5%) Co-official language at federal
level; de jure sole official language in 17, co-official in 4 cantons (out of 26) Luxembourg 562,958 11,000 (2%) 380,000 (67.5%) De jure nationwide co-official
language Liechtenstein 37,370 32,075 (85.8%) 5,200 (13.
</item 76>

<item 77>
Catalan language
Catalan shares many traits with its neighboring Romance languages. However, despite being mostly situated in the Iberian Peninsula, Catalan differs more from
Iberian Romance (such as Spanish and Portuguese) in terms of vocabulary, pronunciation, and grammar than from Gallo-Romance (Occitan, French, Gallo-Italic
languages, etc.). These similarities are most notable with Occitan.
</item 77>

<item 78>
Catalan language
In Majorcan, unstressed vowels reduce to four: /a e ɛ/ follow the Eastern Catalan reduction pattern; however /o ɔ/ reduce to [o], with /u/ remaining distinct,
as in Western Catalan.
</item 78>

<item 79>
Escó
Escó, or in local Aragonese Esco, is an almost deserted village in the region of Jacetania, province of Zaragoza, Aragon, Spain, located next to the Yesa
Reservoir.
</item 79>

<item 80>
Layana
Layana is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 120
inhabitants.
</item 80>

<item 81>
Dialect
The extent to which the dialects are spoken varies according to a number of factors: In Northern Germany, dialects are less common than in the South. In cities,
dialects are less common than on the countryside. In a public environment, dialects are less common than in a familiar environment.
</item 81>

<item 82>
FC Barcelona
Barcelona won the treble in the 2014–2015 season, winning La Liga, Copa del Rey and UEFA Champions League titles, and became the first European team to have won
the treble twice. On 17 May, the club clinched their 23rd La Liga title after defeating Atlético Madrid. This was Barcelona's seventh La Liga title in the last
ten years. On 30 May, the club defeated Athletic Bilbao in the Copa del Rey final at Camp Nou. On 6 June, Barcelona won the UEFA Champions League final with a
3–1 win against Juventus, which completed the treble, the club's second in 6 years. Barcelona's attacking trio of Messi, Suárez and Neymar, dubbed MSN, scored
122 goals in all competitions, the most in a season for an attacking trio in Spanish football history.
</item 82>

<item 83>
Sant Martí d'Empúries
Sant Martí d'Empúries is an entity of the town of L'Escala. It is located next to the ruins of Empúries or Empòrion. Ancient Greeks established the settlement
in the 6th century BC. It was the county seat until 1079 Empúries moved to Castelló d'Empúries place less exposed to attack.
</item 83>

<item 84>
Dialect
Today the boundaries of the Ukrainian language to the Russian language are still not drawn clearly, with an intermediate dialect between them, called Surzhyk,
developing in Ukraine.
</item 84>

<item 85>
Catalan language
The dialects of the Catalan language feature a relative uniformity, especially when compared to other Romance languages; both in terms of vocabulary, semantics,
syntax, morphology, and phonology. Mutual intelligibility between dialects is very high, estimates ranging from 90% to 95%. The only exception is the isolated
idiosyncratic Alguerese dialect.
</item 85>

<item 86>
Cyprus
Cyprus has two official languages, Greek and Turkish. Armenian and Cypriot Maronite Arabic are recognised as minority languages. Although without official
status, English is widely spoken and it features widely on road signs, public notices, and in advertisements, etc. English was the sole official language during
British colonial rule and the lingua franca until 1960, and continued to be used (de facto) in courts of law until 1989 and in legislation until 1996. 80.4% of
Cypriots are proficient in the English language as a second language. Russian is widely spoken among the country's minorities, residents and citizens of
post-Soviet countries, and Pontic Greeks. Russian, after English and Greek, is the third language used on many signs of shops and restaurants, particularly in
Limassol and Paphos. In addition to these languages, 12% speak French and 5% speak German.
</item 86>

<item 87>
Catalan language
Despite its relative lexical unity, the two dialectal blocks of Catalan (Eastern and Western) show some differences in word choices. Any lexical divergence
within any of the two groups can be explained as an archaism. Also, usually Central Catalan acts as an innovative element.
</item 87>

<item 88>
Dutch language
Until roughly the 16th century, speakers of all the varieties of the West Germanic languages from the mouth of the Rhine to the Alps had been accustomed to
refer to their native speech as Dietsch, (Neder)duyts or some other cognate of theudisk. This let inevitably to confusion since similar terms referred to
different languages. Therefore, in the 16th century, a differentiation took place. Owing to Dutch commercial and colonial rivalry in the 16th and 17th
centuries, the English term came to refer exclusively to the Dutch. A notable exception is Pennsylvania Dutch, which is a West Central German variety called
Deitsch by its speakers. Jersey Dutch, on the other hand, as spoken until the 1950s in New Jersey, is a Dutch-based creole.
</item 88>

<item 89>
Valley girl
Valley girl is a socio - economic stereotype depicting a class of women characterized by the colloquial California English dialect Valleyspeak and materialism.
</item 89>

<item 90>
Catalan language
Western Catalan comprises the two dialects of Northwestern Catalan and Valencian; the Eastern block comprises four dialects: Central Catalan, Balearic,
Rossellonese, and Alguerese. Each dialect can be further subdivided in several subdialects.
</item 90>

<item 91>
Valencia
The city went through serious troubles in the mid-fourteenth century. On the one hand were the decimation of the population by the Black Death of 1348 and
subsequent years of epidemics — and on the other, the series of wars and riots that followed. Among these were the War of the Union, a citizen revolt against
the excesses of the monarchy, led by Valencia as the capital of the kingdom — and the war with Castile, which forced the hurried raising of a new wall to resist
Castilian attacks in 1363 and 1364. In these years the coexistence of the three communities that occupied the city—Christian, Jewish and Muslim — was quite
contentious. The Jews who occupied the area around the waterfront had progressed economically and socially, and their quarter gradually expanded its boundaries
at the expense of neighbouring parishes. Meanwhile, Muslims who remained in the city after the conquest were entrenched in a Moorish neighbourhood next to the
present-day market Mosen Sorel. In 1391 an uncontrolled mob attacked the Jewish quarter, causing its virtual disappearance and leading to the forced conversion
of its surviving members to Christianity. The Muslim quarter was attacked during a similar tumult among the populace in 1456, but the consequences were minor.
</item 91>

<item 92>
Palau Güell
The Palau Güell (, ) is a mansion designed by the architect Antoni Gaudí for the industrial tycoon Eusebi Güell and built between 1886 and 1888. It is situated
on the Carrer Nou de la Rambla, in the El Raval neighbourhood of the city of Barcelona in Catalonia, Spain. It is part of the UNESCO World Heritage Site "Works
of Antoni Gaudí".
</item 92>

<item 93>
Czech language
The languages have not undergone the deliberate highlighting of minor linguistic differences in the name of nationalism as has occurred in the Bosnian, Serbian
and Croatian standards of Serbo-Croatian. However, most Slavic languages (including Czech) have been distanced in this way from Russian influences because of
widespread public resentment against the former Soviet Union (which occupied Czechoslovakia in 1968). Czech and Slovak form a dialect continuum, with great
similarity between neighboring Czech and Slovak dialects. (See "Dialects" below.)
</item 93>

<item 94>
Catalan language
In Eastern Catalan (except Majorcan), unstressed vowels reduce to three: /a e ɛ/ > [ə]; /o ɔ u/ > [u]; /i/ remains distinct. There are a few instances of
unreduced [e], [o] in some words. Alguerese has lowered [ə] to [a].
</item 94>

<item 95>
Crown of Aragon
Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism, Greek Orthodoxy Government Feudal monarchy subject to
pacts Monarch 1162 -- 1164 Petronilla (first) 1479 - 1504 1479 -- 1516 Isabella I and Ferdinand II 1700 -- 1716 Charles III (last) Legislature Cortz d'Aragón
Corts Catalanes Corts Valencianes Historical era Middle Ages / Early modern period Union of the Kingdom of Aragon and the County of Barcelona 1162 Conquest of
the Kingdom of Majorca 1231 Conquest of the Kingdom of Valencia 1238 -- 1245 Conquest of the Kingdom of Sardinia 1324 -- 1420 Union of Ferdinand II and Isabella
I 19 October 1469 Conquest of the Kingdom of Naples 1501 -- 1504 Nueva Planta decrees 1716 Area 1443 250,000 km (97,000 sq mi) Preceded by Succeeded by Kingdom
of Aragon County of Barcelona Habsburg Spain Today part of Andorra France Greece Italy Malta Spain Tunisia
</item 95>

<item 96>
Josep Domènech i Estapà
Catalana de Gas i electricitat building and water tower (1908), the Church of Our Lady of Carmen (Església de la Mare de Déu del Carme) and Carmelite convent
(1910-1921, finished by his son Josep Domènech i Mansana) and Magoria station (1912). He also headed the construction of the Hospital Clínic (1895-1906), based
on a design by Ignasi C. Bartrolí (1881). In the town of Viladrau, he built the Hotel Bofill (1898).
</item 96>

<item 97>
Dutch language
Dutch dialects and regional languages are not spoken as often as they used to be. Recent research by Geert Driessen shows that the use of dialects and regional
languages among both Dutch adults and youth is in heavy decline. In 1995, 27 percent of the Dutch adult population spoke a dialect or regional language on a
regular basis, while in 2011 this was no more than 11 percent. In 1995, 12 percent of the primary school aged children spoke a dialect or regional language,
while in 2011 this had declined to 4 percent. Of the three officially recognized regional languages Limburgish is spoken most (in 2011 among adults 54%, among
children 31%) and Dutch Low Saxon least (adults 15%, children 1%); Frisian occupies a middle position (adults 44%, children 22%).
</item 97>

<item 98>
Dialect
The classification of speech varieties as dialects or languages and their relationship to other varieties of speech can be controversial and the verdicts
inconsistent. English and Serbo-Croatian illustrate the point. English and Serbo-Croatian each have two major variants (British and American English, and
Serbian and Croatian, respectively), along with numerous other varieties. For political reasons, analyzing these varieties as "languages" or "dialects" yields
inconsistent results: British and American English, spoken by close political and military allies, are almost universally regarded as dialects of a single
language, whereas the standard languages of Serbia and Croatia, which differ from each other to a similar extent as the dialects of English, are being treated
by some linguists from the region as distinct languages, largely because the two countries oscillate from being brotherly to being bitter enemies. (The
Serbo-Croatian language article deals with this topic much more fully.)
</item 98>

<item 99>
Dialect
The Low German varieties spoken in Germany are often counted among the German dialects. This reflects the modern situation where they are roofed by standard
German. This is different from the situation in the Middle Ages when Low German had strong tendencies towards an ausbau language.
</item 99>

<item 100>
Hokkien
Quite a few words from the variety of Old Chinese spoken in the state of Wu (where the ancestral language of Min and Wu dialect families originated and which
was likely influenced by the Chinese spoken in the state of Chu which itself was not founded by Chinese speakers),[citation needed] and later words from Middle
Chinese as well, have retained the original meanings in Hokkien, while many of their counterparts in Mandarin Chinese have either fallen out of daily use, have
been substituted with other words (some of which are borrowed from other languages while others are new developments), or have developed newer meanings. The
same may be said of Hokkien as well, since some lexical meaning evolved in step with Mandarin while others are wholly innovative developments.
</item 100>
=== END ITEM id=bffa451fd92e046c ===
