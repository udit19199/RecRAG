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

This file has 5 items.

=== ITEM id=c27ef26c85d3cfdd ===
Gold sentences and facts:
Sentence 0: Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto: Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:`` Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October 1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 / sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,479 (148th) GDP (nominal) 2014 estimate Total $2.498 billion Per capita $3,330 HDI (2015) 0.605 medium 133rd Currency United States Dollar (USD) Time zone (UTC + 9) Drives on the left Calling code + 670 ISO 3166 code TL Internet TLD. tl Website timor-leste.gov.tl Fifteen further ``national languages ''are recognised by the Constitution. Centavo coins also used.. tp has been phased out.
  Fact 0.0: The official name of the country is Democratic Republic of Timor-Leste (Tetum: Repúblika Demokrátika Timór Lorosa'e; Portuguese: República Democrática de Timor-Leste).
  Fact 0.1: The motto is 'Unidade, Acção, Progresso' in Portuguese, meaning 'Unity, Action, Progress'.
  Fact 0.2: The Tetum motto is 'Unidade, Asaun, Progresu'.
  Fact 0.3: The anthem is 'Pátria' in Portuguese, meaning 'Fatherland'.
  Fact 0.4: The capital and largest city is Dili.
  Fact 0.5: Dili's coordinates are 8°20′S 125°20′E.
  Fact 0.6: The official languages are Tetum and Portuguese.
  Fact 0.7: There are 15 national languages.
  Fact 0.8: The national languages include Atauru, Baikeno, Bekais, Bunak, Fataluku, Galoli, Habun, Idalaka, Kawaimina, Kemak, Makalero, Makasae, Makuva, Mambai, and Tokodede.
  Fact 0.9: In 2010, 96.9% of the population was Roman Catholic.
  Fact 0.10: In 2010, 3.1% of the population followed other religions.
  Fact 0.11: The demonym is East Timorese or Timorese; the informal demonym is Maubere.
  Fact 0.12: The government is a unitary semi-presidential constitutional republic.
  Fact 0.13: The President is Francisco Guterres.
  Fact 0.14: The Prime Minister is Mari Alkatiri.
  Fact 0.15: The legislature is the National Parliament.
  Fact 0.16: The formation was Portuguese Timor in the 16th century.
  Fact 0.17: Independence was declared on 28 November 1975.
  Fact 0.18: Annexation by Indonesia occurred on 17 July 1976.
  Fact 0.19: The country was administered by UNTAET from 25 October 1999.
  Fact 0.20: Independence was restored on 20 May 2002.
  Fact 0.21: The total area is 15,410 km² (5,950 sq mi), ranked 154th; water area is negligible.
  Fact 0.22: The 2015 census population was 1,167,242.
  Fact 0.23: The population density is 78 per km² (202.0 per sq mi).
  Fact 0.24: The 2017 estimate of GDP (PPP) total is $4.567 billion.
  Fact 0.25: The 2017 estimate of GDP (PPP) per capita is $5,479, ranked 148th.
  Fact 0.26: The 2014 estimate of nominal GDP total is $2.498 billion.
  Fact 0.27: The 2014 estimate of nominal GDP per capita is $3,330.
  Fact 0.28: The HDI in 2015 was 0.605, medium, ranked 133rd.
  Fact 0.29: The currency is the United States Dollar (USD).
  Fact 0.30: The time zone is UTC+9.
  Fact 0.31: Traffic drives on the left.
  Fact 0.32: The calling code is +670.
  Fact 0.33: The ISO 3166 code is TL.
  Fact 0.34: The internet TLD is .tl.
  Fact 0.35: The website is timor-leste.gov.tl.
  Fact 0.36: Fifteen further national languages are recognised by the Constitution.
  Fact 0.37: Centavo coins are also used.
  Fact 0.38: The .tp TLD has been phased out.
Sentence 1: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August 2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July 15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth commission to be bilateral.
  Fact 1.0: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission.
  Fact 1.1: The Indonesia–Timor Leste Commission on Truth and Friendship was established jointly by the governments of Indonesia and East Timor in August 2005.
  Fact 1.2: The commission was officially created to investigate acts of violence that occurred around the 1999 independence referendum in East Timor.
  Fact 1.3: The commission sought to find the 'conclusive truth' behind the events.
  Fact 1.4: After private hearings and document reviews, the commission handed in its final report on July 15, 2008.
  Fact 1.5: The commission gave its final report to the presidents of both nations.
  Fact 1.6: The final report was fully endorsed by Indonesian President Susilo Bambang Yudhoyono.
  Fact 1.7: The report provided the first acknowledgement by the government of Indonesia of human rights violations committed by state institutions in Timor.
  Fact 1.8: The commission is notable for being the first modern truth commission to be bilateral.
Sentence 2: Arie Supriyatna (born on December 25, 1984) is an Indonesian footballer who currently plays for PSMS Medan in the Indonesia Super League.
  Fact 2.0: Arie Supriyatna was born on December 25, 1984.
  Fact 2.1: Arie Supriyatna is an Indonesian footballer.
  Fact 2.2: Arie Supriyatna currently plays for PSMS Medan in the Indonesia Super League.

Retrieved items:
<item 1>
Arie Supriyatna
Arie Supriyatna (born on December 25, 1984) is an Indonesian footballer who currently plays for PSMS Medan in the Indonesia Super League.
</item 1>

<item 2>
Denny Januar Ali
Denny Januar Ali, known as Denny JA (born 4 January 1963 in Palembang, South Sumatra) is an intellectual entrepreneur and best-selling author. He holds records
in the academic, political, social media, literature and cultural worlds in Indonesia.
</item 2>

<item 3>
East Timor
Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto:
Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:``
Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34
° S 125.34 ° E ﻿ / - 8.34; 125.
</item 3>

<item 4>
Myanmar
The impact of the post-election reforms has been observed in numerous areas, including ASEAN's approval of Myanmar's bid for the position of ASEAN chair in
2014; the visit by United States Secretary of State Hillary Clinton in December 2011 for the encouragement of further progress, which was the first visit by a
Secretary of State in more than fifty years, during which Clinton met with the Burmese president and former military commander Thein Sein, as well as opposition
leader Aung San Suu Kyi; and the participation of Aung San Suu Kyi's National League for Democracy (NLD) party in the 2012 by-elections, facilitated by the
government's abolition of the laws that previously barred the NLD. As of July 2013, about 100 political prisoners remain imprisoned, while conflict between the
Burmese Army and local insurgent groups continues.
</item 4>

<item 5>
Kenya
Kenya is a presidential representative democratic republic. The president is both the head of state and head of government, and of a multi-party system.
Executive power is exercised by the government. Legislative power is vested in both the government and the National Assembly and the Senate. The Judiciary is
independent of the executive and the legislature. There was growing concern especially during former president Daniel arap Moi's tenure that the executive was
increasingly meddling with the affairs of the judiciary.Kenya has a high degree of corruption according to Transparency International's Corruption Perception
Index (CPI), a metric which attempts to gauge the prevalence of public sector corruption in various countries. In 2012, the nation placed 139th out of 176 total
countries in the CPI, with a score of 27/100. However, there are several rather significant developments with regards to curbing corruption from the Kenyan
government, for instance, the establishment of a new and independent Ethics and Anti-Corruption Commission (EACC).
</item 5>

<item 6>
Sino-Indonesian Dual Nationality Treaty
The Sino-Indonesian Dual Nationality Treaty was a bilateral agreement between the People's Republic of China and the Republic of Indonesia that forced Chinese
Indonesians with dual nationality of both countries to choose citizenship of just one. It was signed by Zhou Enlai, Premier and Foreign Minister of China, and
Sunario, Foreign Minister of Indonesia, on 22 April 1955 during the Asian–African Conference in Bandung. Following ratification by both parties, the treaty came
into force on 20 January 1960 after an exchange of the instruments of ratification in Beijing.
</item 6>

<item 7>
Myanmar
Myanmar has received extensive military aid from China in the past Myanmar has been a member of ASEAN since 1997. Though it gave up its turn to hold the ASEAN
chair and host the ASEAN Summit in 2006, it chaired the forum and hosted the summit in 2014. In November 2008, Myanmar's political situation with neighbouring
Bangladesh became tense as they began searching for natural gas in a disputed block of the Bay of Bengal. Controversy surrounding the Rohingya population also
remains an issue between Bangladesh and Myanmar.
</item 7>

<item 8>
Indonesia–Timor Leste Commission of Truth and Friendship
The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August
2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and
sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July
15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the
government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth
commission to be bilateral.
</item 8>

<item 9>
Josip Broz Tito
Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments.
For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's
neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile
after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala
under Kjell Eugenio Laugerud García.
</item 9>

<item 10>
Arisan!
Arisan! is a 2003 Indonesian film that has drawn more than 100,000 viewers. It is the first Indonesian film with a gay theme, and the first Indonesian film to
use high-definition color enhancement. It uses a mixture of English, standard Indonesian and Jakartan slang. "Arisan!" became the second film in Indonesian film
history to win all six major awards in Festival Film Indonesia (FFI), including Best Picture, Best Director, Best Actor, Best Actress, Best Supporting Actor,
and Best Supporting Actress, after "Ibunda" in 1986. "Arisan!" was also the first film in Indonesian film history to include two men kissing, by the characters
Sakti and Nino (Tora Sudiro and Surya Saputra). Because of this, the two won Best Actor and Best Supporting Actor at the Festival Film Indonesia (FFI).
</item 10>
=== END ITEM id=c27ef26c85d3cfdd ===

=== ITEM id=e69e91179d01ddf9 ===
Gold sentences and facts:
Sentence 0: Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and with him the rule of the House of Barcelona came to an end.
  Fact 0.0: Martin the Humane (29 July 1356 – 31 May 1410) was also called the Elder and the Ecclesiastic.
  Fact 0.1: Martin the Humane was King of Aragon, Valencia, Sardinia and Corsica.
  Fact 0.2: Martin the Humane was Count of Barcelona from 1396.
  Fact 0.3: Martin the Humane was King of Sicily from 1409 (as Martin II).
  Fact 0.4: Martin the Humane failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna.
  Fact 0.5: With that failure, the rule of the House of Barcelona came to an end.
Sentence 1: Bijuesca is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 109 inhabitants.
  Fact 1.0: Bijuesca is a municipality located in the province of Zaragoza, Aragon, Spain.
  Fact 1.1: According to the 2004 census (INE), the municipality of Bijuesca has a population of 109 inhabitants.
Sentence 2: The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite, built during the 13th and 14th centuries for the kings of Navarre. The Malbork Castle built for the master of the Teutonic order is an example of Brick Gothic architecture. Partial survivals of former royal residences include the Doge's Palace of Venice, the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon, or the famous Conciergerie, former palace of the kings of France, in Paris.
  Fact 2.0: The Palais des Papes in Avignon is the best complete large royal palace.
  Fact 2.1: The Royal palace of Olite is the best complete large royal palace, alongside the Palais des Papes.
  Fact 2.2: The Royal palace of Olite was built during the 13th and 14th centuries for the kings of Navarre.
  Fact 2.3: The Malbork Castle was built for the master of the Teutonic order.
  Fact 2.4: The Malbork Castle is an example of Brick Gothic architecture.
  Fact 2.5: Partial survivals of former royal residences include the Doge's Palace of Venice.
  Fact 2.6: Partial survivals of former royal residences include the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon.
  Fact 2.7: Partial survivals of former royal residences include the famous Conciergerie, former palace of the kings of France, in Paris.

Retrieved items:
<item 1>
Barizo
Barizo is a fishing town in the northern part of Spain, specifically along the Costa da Morte in the province of A Coruña in the autonomous region of Galicia.
</item 1>

<item 2>
Valencia
The city went through serious troubles in the mid-fourteenth century. On the one hand were the decimation of the population by the Black Death of 1348 and
subsequent years of epidemics — and on the other, the series of wars and riots that followed. Among these were the War of the Union, a citizen revolt against
the excesses of the monarchy, led by Valencia as the capital of the kingdom — and the war with Castile, which forced the hurried raising of a new wall to resist
Castilian attacks in 1363 and 1364. In these years the coexistence of the three communities that occupied the city—Christian, Jewish and Muslim — was quite
contentious. The Jews who occupied the area around the waterfront had progressed economically and socially, and their quarter gradually expanded its boundaries
at the expense of neighbouring parishes. Meanwhile, Muslims who remained in the city after the conquest were entrenched in a Moorish neighbourhood next to the
present-day market Mosen Sorel. In 1391 an uncontrolled mob attacked the Jewish quarter, causing its virtual disappearance and leading to the forced conversion
of its surviving members to Christianity. The Muslim quarter was attacked during a similar tumult among the populace in 1456, but the consequences were minor.
</item 2>

<item 3>
Valencia
Valencia has experienced a surge in its cultural development during the last thirty years, exemplified by exhibitions and performances at such iconic
institutions as the Palau de la Música, the Palacio de Congresos, the Metro, the City of Arts and Sciences (Ciutat de les Arts i les Ciències), the Valencian
Museum of Enlightenment and Modernity (Museo Valenciano de la Ilustracion y la Modernidad), and the Institute of Modern Art (Instituto Valenciano de Arte
Moderno). The various productions of Santiago Calatrava, a renowned structural engineer, architect, and sculptor and of the architect Félix Candela have
contributed to Valencia's international reputation. These public works and the ongoing rehabilitation of the Old City (Ciutat Vella) have helped improve the
city's livability and tourism is continually increasing.
</item 3>

<item 4>
José Enrique Varela
José Enrique Varela Iglesias, 1st Marquis of San Fernando de Varela (April 17, 1891 – March 24, 1951) was a Spanish military officer noted for his role as a
Nationalist commander in the Spanish Civil War.
</item 4>

<item 5>
Gothic architecture
The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite, built during the 13th and 14th centuries for the
kings of Navarre. The Malbork Castle built for the master of the Teutonic order is an example of Brick Gothic architecture. Partial survivals of former royal
residences include the Doge's Palace of Venice, the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon, or the famous
Conciergerie, former palace of the kings of France, in Paris.
</item 5>

<item 6>
Universitat (Barcelona Metro)
Universitat is a Barcelona Metro station named after Plaça de la Universitat, split between Eixample and Ciutat Vella districts of Barcelona, where the station
is located in. This square holds the historical building of Universitat de Barcelona, celebrated for its neo-gothic style. The station is accessible for
disabled persons since 1995, when Barcelona Metro line 2 opened its platforms. It is served by TMB-operated Barcelona Metro lines L1 and L2.
</item 6>

<item 7>
Josep Domènech i Estapà
His works in Barcelona include the church of Sant Andreu del Palomar (1881, with Pere Falqués), Teatre Poliorama and Reial Acadèmia de les Ciències (1883),
Palau de la Justícia - Palace of Justice courthouse (1887-1908, with Enric Sagnier i Villavecchia), Palau Montaner, now the Delegación del Gobierno Español
(Delegation of the Spanish Government) in Barcelona (1889-1896, with Lluís Domènech i Montaner), the University of Barcelona's Faculty of Medicine (1904),
Modelo prison (1904, with Salvador Vinyals i Sabaté), the Amparo de Santa Lucía / Empar de Santa Llúcia home for the blind, which eventually became the Museu de
la Ciència de Barcelona, now known as CosmoCaixa Barcelona (1904-1909), the Fabra Observatory (1906), Catalana de Gas i electricitat building and water tower
(1908),
</item 7>

<item 8>
Josep Domènech i Estapà
Catalana de Gas i electricitat building and water tower (1908), the Church of Our Lady of Carmen (Església de la Mare de Déu del Carme) and Carmelite convent
(1910-1921, finished by his son Josep Domènech i Mansana) and Magoria station (1912). He also headed the construction of the Hospital Clínic (1895-1906), based
on a design by Ignasi C. Bartrolí (1881). In the town of Viladrau, he built the Hotel Bofill (1898).
</item 8>

<item 9>
Berdejo
Berdejo is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 66
inhabitants.
</item 9>

<item 10>
Palau Güell
The Palau Güell (, ) is a mansion designed by the architect Antoni Gaudí for the industrial tycoon Eusebi Güell and built between 1886 and 1888. It is situated
on the Carrer Nou de la Rambla, in the El Raval neighbourhood of the city of Barcelona in Catalonia, Spain. It is part of the UNESCO World Heritage Site "Works
of Antoni Gaudí".
</item 10>

<item 11>
Martin of Aragon
Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of
Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and
with him the rule of the House of Barcelona came to an end.
</item 11>

<item 12>
Monastery of Aguas Vivas
The Monastery of Santa María de Aguas Vivas, located in the municipality of Carcaixent (Valencia), Spain, is a religious building dating back to the 13th
century.
</item 12>

<item 13>
Guijo de Santa Bárbara
Guijo de Santa Bárbara is a municipality located in the province of Cáceres, Extremadura, Spain. According to the 2005 census (INE), the municipality has a
population of 429 inhabitants.
</item 13>

<item 14>
Museu d'Art Jaume Morera
The Museu d'Art Jaume Morera (Jaume Morera Art Museum) is a museum in Lleida (Catalonia) created by the Diputació de Lleida and the Lleida City Council ("La
Paeria") with the collaboration of the painter Jaume Morera i Galícia. It is the museum of modern and contemporary art of the city of Lleida. Today is
municipally owned and receives financial support from the "Diputació de Lleida" and the Department of Culture of the Generalitat of Catalonia. Its entrance is
free.
</item 14>

<item 15>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
</item 15>

<item 16>
Sant Martí d'Empúries
Sant Martí d'Empúries is an entity of the town of L'Escala. It is located next to the ruins of Empúries or Empòrion. Ancient Greeks established the settlement
in the 6th century BC. It was the county seat until 1079 Empúries moved to Castelló d'Empúries place less exposed to attack.
</item 16>

<item 17>
Valencia
World-renowned (and city-born) architect Santiago Calatrava produced the futuristic City of Arts and Sciences (Ciutat de les Arts i les Ciències), which
contains an opera house/performing arts centre, a science museum, an IMAX cinema/planetarium, an oceanographic park and other structures such as a long covered
walkway and restaurants. Calatrava is also responsible for the bridge named after him in the centre of the city. The Music Palace (Palau De La Música) is
another noteworthy example of modern architecture in Valencia.
</item 17>

<item 18>
FC Barcelona
After the construction was complete there was no further room for expansion at Les Corts. Back-to-back La Liga titles in 1948 and 1949 and the signing of László
Kubala in June 1950, who would later go on to score 196 goals in 256 matches, drew larger crowds to the games. The club began to make plans for a new stadium.
The building of Camp Nou commenced on 28 March 1954, before a crowd of 60,000 Barça fans. The first stone of the future stadium was laid in place under the
auspices of Governor Felipe Acedo Colunga and with the blessing of Archbishop of Barcelona Gregorio Modrego. Construction took three years and ended on 24
September 1957 with a final cost of 288 million pesetas, 336% over budget.
</item 18>

<item 19>
Bijuesca
Bijuesca is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 109
inhabitants.
</item 19>

<item 20>
Crown of Aragon
Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism, Greek Orthodoxy Government Feudal monarchy subject to
pacts Monarch 1162 -- 1164 Petronilla (first) 1479 - 1504 1479 -- 1516 Isabella I and Ferdinand II 1700 -- 1716 Charles III (last) Legislature Cortz d'Aragón
Corts Catalanes Corts Valencianes Historical era Middle Ages / Early modern period Union of the Kingdom of Aragon and the County of Barcelona 1162 Conquest of
the Kingdom of Majorca 1231 Conquest of the Kingdom of Valencia 1238 -- 1245 Conquest of the Kingdom of Sardinia 1324 -- 1420 Union of Ferdinand II and Isabella
I 19 October 1469 Conquest of the Kingdom of Naples 1501 -- 1504 Nueva Planta decrees 1716 Area 1443 250,000 km (97,000 sq mi) Preceded by Succeeded by Kingdom
of Aragon County of Barcelona Habsburg Spain Today part of Andorra France Greece Italy Malta Spain Tunisia
</item 20>
=== END ITEM id=e69e91179d01ddf9 ===

=== ITEM id=0ad112f9d96cd94e ===
Gold sentences and facts:
Sentence 0: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 0.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 0.1: Anhalt-Bitterfeld is a neighboring district of Wittenberg.
  Fact 0.2: Dessau-Roßlau is a neighboring district-free city of Wittenberg.
  Fact 0.3: Potsdam-Mittelmark is a neighboring district of Wittenberg.
  Fact 0.4: Teltow-Fläming is a neighboring district of Wittenberg.
  Fact 0.5: Elbe-Elster is a neighboring district of Wittenberg.
  Fact 0.6: Potsdam-Mittelmark, Teltow-Fläming, and Elbe-Elster are in Brandenburg.
  Fact 0.7: Nordsachsen is a neighboring district of Wittenberg.
  Fact 0.8: Nordsachsen is in the Free State of Saxony.
Sentence 1: Nuestra Señora de la Porteria Parish Church (also "Our Lady of the Gate Parish Church"), commonly known as Daraga Church, is a Roman Catholic Church in the municipality of Daraga, Albay, Philippines under the jurisdiction of the Roman Catholic Diocese of Legazpi. The church was built by the Franciscans in 1772 under the patronage of the Our Lady of the Gate. Certain church sections were declared as a National Cultural Treasure of the Philippines in 2007.
  Fact 1.0: Nuestra Señora de la Porteria Parish Church is also known as "Our Lady of the Gate Parish Church".
  Fact 1.1: Nuestra Señora de la Porteria Parish Church is commonly known as Daraga Church.
  Fact 1.2: Nuestra Señora de la Porteria Parish Church is a Roman Catholic Church.
  Fact 1.3: Nuestra Señora de la Porteria Parish Church is in the municipality of Daraga, Albay, Philippines.
  Fact 1.4: Nuestra Señora de la Porteria Parish Church is under the jurisdiction of the Roman Catholic Diocese of Legazpi.
  Fact 1.5: Nuestra Señora de la Porteria Parish Church was built by the Franciscans.
  Fact 1.6: Nuestra Señora de la Porteria Parish Church was built in 1772.
  Fact 1.7: Nuestra Señora de la Porteria Parish Church was built under the patronage of Our Lady of the Gate.
  Fact 1.8: Certain sections of Nuestra Señora de la Porteria Parish Church were declared a National Cultural Treasure of the Philippines.
  Fact 1.9: Certain sections of Nuestra Señora de la Porteria Parish Church were declared a National Cultural Treasure of the Philippines in 2007.
Sentence 2: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 2.0: There were significant earlier attempts to reform the Catholic Church before Luther.
  Fact 2.1: Jan Hus attempted to reform the Catholic Church before Luther.
  Fact 2.2: Peter Waldo attempted to reform the Catholic Church before Luther.
  Fact 2.3: John Wycliffe attempted to reform the Catholic Church before Luther.
  Fact 2.4: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 2.5: Luther began by criticising the sale of indulgences.
  Fact 2.6: Luther insisted that the Pope had no authority over purgatory.
  Fact 2.7: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 2.8: The Protestant Reformation incorporated doctrinal changes, including a complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 2.9: The Protestant Reformation incorporated the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 2.10: The core motivation behind the doctrinal changes of the Reformation was theological.
  Fact 2.11: Many other factors played a part in the Reformation, including the rise of nationalism.
  Fact 2.12: Another factor in the Reformation was the Western Schism, which eroded loyalty to the Papacy.
  Fact 2.13: Another factor in the Reformation was the perceived corruption of the Roman Curia.
  Fact 2.14: Another factor in the Reformation was the impact of humanism.
  Fact 2.15: Another factor in the Reformation was the new learning of the Renaissance, which questioned much traditional thought.
Sentence 3: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 3.0: Martin Luther harshly polemicized against his Roman Catholic opponents over issues concerning Mary and the saints.
  Fact 3.1: Theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church.
  Fact 3.2: Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 3.3: Luther held fast to the belief that Mary was the Theotokos or Mother of God.
  Fact 3.4: Luther was a firm adherent of the Immaculate Conception some three hundred years before its dogmatization.
  Fact 3.5: The Immaculate Conception was dogmatized by Pope Pius IX in 1854.
  Fact 3.6: Others maintain that Luther changed his position on the Immaculate Conception in later years.
  Fact 3.7: At that time, the Immaculate Conception was undefined in the Church.
  Fact 3.8: Luther maintained the sinlessness of Mary throughout her life.
  Fact 3.9: For Luther, early in his life, the Assumption of Mary was an understood fact.
  Fact 3.10: Luther later stated that the Bible did not say anything about the Assumption of Mary.
  Fact 3.11: Luther later stopped celebrating the feast of the Assumption of Mary.
  Fact 3.12: Important to Luther was the belief that Mary and the saints do live on after death.
  Fact 3.13: Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary.
  Fact 3.14: Luther's preaching and argument about the veneration of Mary ranged from childlike piety to sophisticated polemics.
  Fact 3.15: Luther's views on Mary are intimately linked to his Christocentric theology.
  Fact 3.16: Luther's views on Mary are linked to the consequences of his Christocentric theology for liturgy and piety.
  Fact 3.17: Luther, while revering Mary, came to criticize the "Papists" for blurring the line between high admiration of the grace of God wherever it is seen in a human being and religious service given to another creature.
  Fact 3.18: Luther considered the Roman Catholic practice of celebrating saints' days to be idolatry.
  Fact 3.19: Luther considered the Roman Catholic practice of making intercessory requests addressed especially to Mary and other departed saints to be idolatry.
  Fact 3.20: Luther's final thoughts on Marian devotion and veneration are preserved in a sermon.
  Fact 3.21: The sermon was preached at Wittenberg.
  Fact 3.22: The sermon was preached only a month before Luther's death.

Retrieved items:
<item 1>
Catholic Church in England and Wales
The English Church was brought back under papal authority in 1553 and doctrinal and liturgical conformity at the beginning of the reign of Queen Mary I. The
restoration of papal authority was celebrated by the majority of the nation and enforced by the Marian persecutions against Protestants. Her harshness was a
success but at the cost of alienating a fairly large section of English society which had been moving away from some traditional Catholic devotional practices.
The English it seems were quite caught up with the reforming movement on the Continent. At the time they were neither Calvinist nor Lutheran, but certainly
leaning toward Protestantism (and by the late 16th century, were certainly Protestant).
</item 1>

<item 2>
Wittenberg (district)
Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of
Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
</item 2>

<item 3>
Church of St. Leodegar (Lucerne)
The Church of St. Leodegar (German: St. Leodegar im Hof or Hofkirche St. Leodegar) is a Roman Catholic church in the city of Lucerne, Switzerland. It was built
in parts from 1633 to 1639 on the foundation of the Roman basilica which had burnt in 1633. This church was one of the few built north of the Alps during the
Thirty Years War and one of the largest art history rich churches of the German late renaissance period.
</item 3>

<item 4>
Mary, mother of Jesus
Protestants in general reject the veneration and invocation of the Saints.:1174 Protestants typically hold that Mary was the mother of Jesus, but was an
ordinary woman devoted to God. Therefore, there is virtually no Marian veneration, Marian feasts, Marian pilgrimages, Marian art, Marian music or Marian
spirituality in today's Protestant communities. Within these views, Roman Catholic beliefs and practices are at times rejected, e.g., theologian Karl Barth
wrote that "the heresy of the Catholic Church is its Mariology".
</item 4>

<item 5>
Daraga Church
Nuestra Señora de la Porteria Parish Church (also "Our Lady of the Gate Parish Church"), commonly known as Daraga Church, is a Roman Catholic Church in the
municipality of Daraga, Albay, Philippines under the jurisdiction of the Roman Catholic Diocese of Legazpi. The church was built by the Franciscans in 1772
under the patronage of the Our Lady of the Gate. Certain church sections were declared as a National Cultural Treasure of the Philippines in 2007.
</item 5>

<item 6>
Katharina von Bora
Katharina von Bora (; 29 January 1499 – 20 December 1552), after her wedding Katharina Luther, also referred to as "die Lutherin" ("the Lutheress"), was the
wife of Martin Luther, German reformer and a seminal figure of the Protestant Reformation. Beyond what is found in the writings of Luther and some of his
contemporaries, little is known about her. Despite this, Katharina is often considered one of the most important participants in the Reformation because of her
role in helping to define Protestant family life and setting the tone for clergy marriages.
</item 6>

<item 7>
Reformation
Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe --
Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences,
insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The
Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola
scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these
changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the
perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
</item 7>

<item 8>
Erfurt Cathedral
Erfurt Cathedral (, officially "Hohe Domkirche St. Marien zu Erfurt", English: Cathedral Church of St Mary at Erfurt), also known as St Mary's Cathedral, is the
largest and oldest church building in the Thuringian city of Erfurt, central Germany. It is the episcopal seat of the Roman Catholic Diocese of Erfurt. The
cathedral was mainly built in the International Gothic style and is located on a hillside overlooking the main town square (, Cathedral Square). Former German
names include and .
</item 8>

<item 9>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 9>

<item 10>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 10>
=== END ITEM id=0ad112f9d96cd94e ===

=== ITEM id=f289303572790d38 ===
Gold sentences and facts:
Sentence 0: Born in Ocala, Florida, Hampton is the youngest of five children of a dentist father and a professional model mother. After graduating high school, Hampton enrolled at Stetson University to pursue a career in law. While in school he not only joined Sigma Nu fraternity (Delta Mu chapter), but caught onto acting. After college he married his current wife Jennifer and the two moved to Los Angeles where they currently reside.
  Fact 0.0: Hampton was born in Ocala, Florida.
  Fact 0.1: Hampton is the youngest of five children.
  Fact 0.2: Hampton's father is a dentist.
  Fact 0.3: Hampton's mother is a professional model.
  Fact 0.4: After graduating high school, Hampton enrolled at Stetson University to pursue a career in law.
  Fact 0.5: While in school, Hampton joined Sigma Nu fraternity (Delta Mu chapter).
  Fact 0.6: While in school, Hampton caught onto acting.
  Fact 0.7: After college, Hampton married his current wife Jennifer.
  Fact 0.8: After college, Hampton and his wife Jennifer moved to Los Angeles.
  Fact 0.9: Hampton and his wife Jennifer currently reside in Los Angeles.
Sentence 1: Ocala (/ oʊ ˈkælə / oh - KAL - ə) is a city located in Northern Florida. As of the 2013 census, its population, estimated by the United States Census Bureau, was 57,468, making it the 45th most populated city in Florida.
  Fact 1.0: Ocala is a city located in Northern Florida.
  Fact 1.1: As of the 2013 census, Ocala's population, estimated by the United States Census Bureau, was 57,468.
  Fact 1.2: Ocala is the 45th most populated city in Florida.

Retrieved items:
<item 1>
Sean Hampton
Born in Ocala, Florida, Hampton is the youngest of five children of a dentist father and a professional model mother. After graduating high school, Hampton
enrolled at Stetson University to pursue a career in law. While in school he not only joined Sigma Nu fraternity (Delta Mu chapter), but caught onto acting.
After college he married his current wife Jennifer and the two moved to Los Angeles where they currently reside.
</item 1>

<item 2>
Hampton Double Square Historic District
The Hampton Double Square Historic District is a historic district located in Hampton, Iowa, United States. It has been listed on the National Register of
Historic Places since 2003. At the time of its nomination it contained 43 resources, which included 28 contributing buildings, two contributing sites, 10
non-contributing buildings, one non-contributing site, one non-contributing structures, and on non-contributing object. The town of Hampton was laid out by H.P.
Allen, who was the county surveyor, in June 1856. The original plat was eight blocks by eight blocks in the shape of an “L”. Near the center of the “L” was the
two-block, or double, square. While many county seats in Iowa have a courthouse square, the double square is a rarity. Four double squares were platted in Iowa,
but only those in Hampton and Sidney survived their early period of development. Estherville's square was platted as a four-block square, but its development
created a double square instead. Hampton has the only symmetrical double square plan in the state. The double square exemplifies the two primary functions of a
public square, both commercial and public development.
</item 2>

<item 3>
Florida
Florida i/ˈflɒrɪdə/ (Spanish for "flowery land") is a state located in the southeastern region of the United States. The state is bordered to the west by the
Gulf of Mexico, to the north by Alabama and Georgia, to the east by the Atlantic Ocean, and to the south by the Straits of Florida and the sovereign state of
Cuba. Florida is the 22nd most extensive, the 3rd most populous, and the 8th most densely populated of the United States. Jacksonville is the most populous city
in Florida, and the largest city by area in the contiguous United States. The Miami metropolitan area is the eighth-largest metropolitan area in the United
States. Tallahassee is the state capital.
</item 3>

<item 4>
Tamiami, Florida
Tamiami is a census-designated place (CDP) in Miami-Dade County, Florida, United States. The population was 55,271 at the 2010 census.
</item 4>

<item 5>
Wade Hampton, South Carolina
Wade Hampton is a census-designated place (CDP) in Greenville County, South Carolina, United States. The population was 20,622 at the 2010 census. It is named
for American Civil War general and South Carolina governor Wade Hampton.
</item 5>

<item 6>
Hampton Falls, New Hampshire
Hampton Falls (formerly the Third Parish and Hampton falls) is a New England town in Rockingham County, New Hampshire, United States. The population was 2,236
at the 2010 census.
</item 6>

<item 7>
List of counties in Florida
There are 67 counties in the state of Florida. It became a territory of the U.S. in 1821 with two counties complementing the provincial divisions retained as a
Spanish territory: Escambia to the west and St. Johns to the east, divided by the Suwannee River. All of the other counties were apportioned from these two
original counties. Florida became the 27th U.S. state in 1845, and its last county was created in 1925 with the formation of Gilchrist County from a segment of
Alachua County. Florida's counties are subdivisions of the state government. In 1968, counties gained the power to develop their own charters. All but two of
Florida's county seats are incorporated municipalities. The exceptions are Crawfordville, county seat of rural Wakulla County, and East Naples, located outside
Naples city limits in Collier County.
</item 7>

<item 8>
Tallahassee, Florida
Tallahassee / ˌtæləˈhæsi / is the capital of the U.S. state of Florida. It is the county seat and only incorporated municipality in Leon County. Tallahassee
became the capital of Florida, then the Florida Territory, in 1824. In 2016, the population was 190,894, making it the 7th - largest city in the U.S state of
Florida, and the 126th - largest city in the United States. The population of the Tallahassee metropolitan area was 379,627 as of 2016. Tallahassee is the
largest city in the Florida Panhandle region, and the main center for trade and agriculture in the Florida Big Bend and Southwest Georgia regions.
</item 8>

<item 9>
South Beach, Florida
South Beach is a census-designated place (CDP) on Orchid Island in Indian River County, Florida, United States. The population was 3,501 at the 2010 census. It
is ranked tenth in Florida locations by per capita income as of 2010.
</item 9>

<item 10>
Hillsborough River State Park
Hillsborough River State Park is located in the northeast corner of Hillsborough County, Florida near Zephyrhills (which is itself in Pasco County). It is a
popular park due to its proximity to the city of Tampa.
</item 10>
=== END ITEM id=f289303572790d38 ===

=== ITEM id=21f4405a68e0f5d0 ===
Gold sentences and facts:
Sentence 0: Bang Bon (Thai: บางบอน, pronounced [bāːŋ bɔ̄ːn]) is one of the 50 districts (khet) of Bangkok, Thailand. Its neighbours, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok, Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province, and Nong Khaem District of Bangkok.
  Fact 0.0: Bang Bon is one of the 50 districts (khet) of Bangkok, Thailand.
Sentence 1: Siddhi Savetsila was born in Bangkok. He comes from an aristocratic background. His father was a high-ranking official in the royal government. His paternal grandfather was Henry Alabaster who was the British consul in Siam during the reign of King Rama IV (Mongkut) and then served as an advisor to King Rama V (Chulalongkorn). His mother was an offspring of the influential Bunnag family, the daughter of Thet Bunnag (later Chao Phraya Suraphan Phisut), making him a direct descendant of Somdet Chao Phraya Borom Maha Prayurawongse.
  Fact 1.0: Siddhi Savetsila was born in Bangkok.
  Fact 1.1: Siddhi Savetsila comes from an aristocratic background.
  Fact 1.2: The father of Siddhi Savetsila was a high-ranking official in the royal government.
  Fact 1.3: The paternal grandfather of Siddhi Savetsila was Henry Alabaster.
  Fact 1.4: Henry Alabaster was the British consul in Siam during the reign of King Rama IV (Mongkut).
  Fact 1.5: Henry Alabaster then served as an advisor to King Rama V (Chulalongkorn).
  Fact 1.6: The mother of Siddhi Savetsila was an offspring of the influential Bunnag family.
  Fact 1.7: The mother of Siddhi Savetsila was the daughter of Thet Bunnag (later Chao Phraya Suraphan Phisut).
  Fact 1.8: Siddhi Savetsila is a direct descendant of Somdet Chao Phraya Borom Maha Prayurawongse.
Sentence 2: The Beach is a 2000 English - language drama film directed by Danny Boyle and based on the 1996 novel of the same name by Alex Garland, which was adapted for the film by John Hodge. The film stars Leonardo DiCaprio, Tilda Swinton, Virginie Ledoyen, Guillaume Canet, and Robert Carlyle. It was filmed on the Thai island Koh Phi Phi.
  Fact 2.0: The Beach is a 2000 English-language drama film.
  Fact 2.1: The Beach was directed by Danny Boyle.
  Fact 2.2: The Beach is based on the 1996 novel of the same name by Alex Garland.
  Fact 2.3: The Beach was adapted for the film by John Hodge.
  Fact 2.4: The Beach stars Leonardo DiCaprio.
  Fact 2.5: The Beach stars Tilda Swinton.
  Fact 2.6: The Beach stars Virginie Ledoyen.
  Fact 2.7: The Beach stars Guillaume Canet.
  Fact 2.8: The Beach stars Robert Carlyle.
  Fact 2.9: The Beach was filmed on the Thai island Koh Phi Phi.

Retrieved items:
<item 1>
Snow White and the Huntsman
Principal photography took place in the United Kingdom. The beach scenes were predominantly filmed in Pembrokeshire, on the Marloes Sands beach near the village
of Marloes between September 26 and 29, 2011. Though the beach was not closed to the public during filming, as filming progressed, certain parts were advised to
be off limits. A computer - generated castle was set on nearby Gateholm island. A field above the beach was used for production purposes, and a special wooden
ramp was built for vehicles and horses to access the beach. The film used academic consultants from the University of Chichester and the University of Oxford
for back - up research on fairy tales and medieval battles. The English band Florence and the Machine recorded ``Breath of Life ''exclusively for the film,
which was reportedly inspired by Theron's character Queen Ravenna.
</item 1>

<item 2>
The Beach (film)
The Beach is a 2000 English - language drama film directed by Danny Boyle and based on the 1996 novel of the same name by Alex Garland, which was adapted for
the film by John Hodge. The film stars Leonardo DiCaprio, Tilda Swinton, Virginie Ledoyen, Guillaume Canet, and Robert Carlyle. It was filmed on the Thai island
Koh Phi Phi.
</item 2>

<item 3>
Sundance Beach
Sundance Beach is a summer village in Alberta, Canada. It is located on the northern shore of Pigeon Lake. Mission Beach is a locality within the summer
village.
</item 3>

<item 4>
South Beach, Florida
South Beach is a census-designated place (CDP) on Orchid Island in Indian River County, Florida, United States. The population was 3,501 at the 2010 census. It
is ranked tenth in Florida locations by per capita income as of 2010.
</item 4>

<item 5>
The Beach (film)
Controversy arose during the making of the film due to 20th Century Fox's bulldozing and landscaping of the natural beach setting of Ko Phi Phi Leh to make it
more ``paradise - like ''. The production altered some sand dunes and cleared some coconut trees and grass to widen the beach. Fox set aside a fund to
reconstruct and return the beach to its natural state; however, lawsuits were filed by environmentalists who believed the damage to the ecosystem was permanent
and restoration attempts had failed. Following shooting of the film, there was a clear flat area at one end of the beach that was created artificially with an
odd layout of trees which was never rectified, and the entire area remained damaged from the original state until the tsunami of 2004.
</item 5>

<item 6>
Stinson Beach, California
Stinson Beach is a census-designated place in Marin County, California, on the west coast of the United States. Stinson Beach is located east-southeast of
Bolinas, at an elevation of 26 feet (8 m). The population of the Stinson Beach CDP (census-designated place) was 632 at the 2010 census.
</item 6>

<item 7>
Sabaka
Sabaka is a 1954 American adventure film written, directed and co-produced by Frank Ferrin that was shot on location in India. Ferrin also produced and directed
the television show "Andy's Gang" where Nino Marcel as Gunga Ram's series of Indian adventures appeared on the show. The film was originally released as The
Hindu in 1953.
</item 7>

<item 8>
Sylvan Beach Union Chapel
Sylvan Beach Union Chapel is a historic interdenominational church building located at Sylvan Beach in Oneida County, New York. It opened on July 3, 1887 and
worship services have been held there every summer since then. The film "The Sterile Cuckoo" starring Liza Minnelli was shot in part at the church.
</item 8>

<item 9>
Grease (film)
The opening beach scene was shot at Malibu's Leo Carrillo State Beach, making explicit reference to From Here to Eternity. The exterior Rydell scenes, including
the basketball, baseball and track segments, were shot at Venice High School in Venice, California, while the Rydell interiors, including the high school dance,
were filmed at Huntington Park High School. The sleepover was shot at a private house in East Hollywood. The Paramount Pictures studio lot was the location of
the scenes that involve Frosty Palace and the musical numbers ``Greased Lightning ''and`` Beauty School Dropout''. The drive - in movie scenes were shot at the
Burbank Pickwick Drive - In (it was closed and torn down in 1989 and a shopping center took its place). The race was filmed at the Los Angeles River, between
the First and Seventh Street Bridges, where many other films have been shot. The final scene where the carnival took place used John Marshall High School. And
due to budget cuts a short scene was filmed at Hazard Park in Los Angeles.
</item 9>

<item 10>
Lost (TV series)
Lost was filmed on Panavision 35 mm cameras almost entirely on the Hawaiian island of Oahu given the easily accessible, wide diversity of filming locations. The
original island scenes for the pilot were filmed at Mokulē'ia Beach, near the northwest tip of the island. Later beach scenes take place in secluded spots of
the famous North Shore. Cave scenes in the first season were filmed on a sound stage built at a Xerox parts warehouse, which had been empty since an employee
mass shooting took place there in 1999.  In 2006, the sound-stage and production offices moved to the Hawaii Film Office-operated Hawaii Film Studio, where the
sets depicting Season 2's "Swan Station" and Season 3's "Hydra Station" interiors were built.Various urban areas in and around Honolulu are used as stand-ins
for locations around the world, including California, New York, Iowa, Miami, South Korea, Iraq, Nigeria, United Kingdom, Paris, Thailand, Berlin, Maldives, and
Australia.
</item 10>
=== END ITEM id=21f4405a68e0f5d0 ===
