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

This file has 4 items.

=== ITEM id=4106b7b46a01407a ===
Gold sentences and facts:
Sentence 0: Vila Franca de Xira () is a municipality in the Lisbon District in Portugal. The population in 2011 was 136,886, in an area of 318.19 km². Situated on both banks of the Tagus River, 32 km north-east of the Portuguese capital Lisbon, settlement in the area dates back to neolithic times, as evidenced by findings in the Cave of Pedra Furada. Vila Franca de Xira is said to have been founded by French followers of Portugal's first king, Afonso Henriques, around 1200.
  Fact 0.0: Vila Franca de Xira is a municipality in the Lisbon District in Portugal.
  Fact 0.1: The population of Vila Franca de Xira in 2011 was 136,886.
  Fact 0.2: Vila Franca de Xira has an area of 318.19 km².
  Fact 0.3: Vila Franca de Xira is situated on both banks of the Tagus River.
  Fact 0.4: Vila Franca de Xira is 32 km north-east of the Portuguese capital Lisbon.
  Fact 0.5: Settlement in the Vila Franca de Xira area dates back to neolithic times.
  Fact 0.6: Evidence of neolithic settlement includes findings in the Cave of Pedra Furada.
  Fact 0.7: Vila Franca de Xira is said to have been founded by French followers of Portugal's first king, Afonso Henriques.
  Fact 0.8: Vila Franca de Xira is said to have been founded around 1200.
Sentence 1: Póvoa de Santa Iria e Forte da Casa is a civil parish in the municipality of Vila Franca de Xira, Portugal. It was formed in 2013 by the merger of the former parishes Póvoa de Santa Iria and Forte da Casa. The population in 2011 was 40,404, in an area of 9.16 km².
  Fact 1.0: Póvoa de Santa Iria e Forte da Casa is a civil parish in the municipality of Vila Franca de Xira, Portugal.
  Fact 1.1: Póvoa de Santa Iria e Forte da Casa was formed in 2013 by the merger of the former parishes Póvoa de Santa Iria and Forte da Casa.
  Fact 1.2: The population of Póvoa de Santa Iria e Forte da Casa in 2011 was 40,404.
  Fact 1.3: Póvoa de Santa Iria e Forte da Casa has an area of 9.16 km².

Retrieved items:
<item 1>
Berdejo
Berdejo is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 66
inhabitants.
</item 1>

<item 2>
Piaçaca River
Piaçaca River is a river of Amapá state in Brazil. It is a tributary of the Vila Nova River which in turn is part of the Amazon River basin.
</item 2>

<item 3>
Castiliscar
Castiliscar is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 395
inhabitants.
</item 3>

<item 4>
Apronia
Saint Apronia () was a nun and saint of the sixth century. She was born near Trier, and was the sister of Bishop Aprus of Toul, from whom she received the veil.
She is recorded as having died at a convent in Troyes. Her feast day is July 15.
</item 4>

<item 5>
Néria Lúcio Buzatto
Néria Lúcio Buzatto (born January 13, 1980, in Monte Santo de Minas) is a lawyer and politician of Brazil. She is affiliated with the Workers Party (Partido dos
Trabalhadores) (PT). She was a councilor in Patrocinio Paulista, she served for 2 terms and is currently vice mayor of Patrocinio Paulista. She was the first
woman to be elected vice mayor of Patrocinio Paulista and the first African-Brazilian to be councilor and mayor of this town. Her mandate was the year of 2007.
</item 5>

<item 6>
Portugal
There are more than 100 freshwater fish species, varying from the giant European catfish (in the Tagus International Natural Park) to some small and endemic
species that live only in small lakes (along the western portion of country, for example). Some of these rare and specific species are highly endangered because
of habitat loss, pollution and drought. Up-welling along the west coast of Portugal makes the sea extremely rich in nutrients and diverse species of marine
fish; the Portuguese marine waters are one of the richest in the world. Marine fish species are more common, and include thousands of species, such as the
sardine (Sardina pilchardus), tuna and Atlantic mackerel. Bioluminescent species are also well represented (including species in different colour spectrum and
forms), like the glowing plankton that are possible to observe in some beaches.
</item 6>

<item 7>
El Valle del Espíritu Santo
El Valle del Espíritu Santo is a village near Porlamar, in the Nueva Esparta state of Venezuela. Founded as the capital of the island in 1529, El Valle del
Espíritu Santo is just north of Porlamar. It is the birth town of Santiago Mariño and his sister, Concepción Mariño, as well as where the patron of the island,
the Virgin of El Valle appeared. In the village there is a has a pink-and-white church (see below) honoring the Virgen del Valle. Visitors go to the village all
year-round, but especially on her feast day in early September.
</item 7>

<item 8>
SP-83
The SP-83 is a highway in the southeastern part of the state of São Paulo in Brazil. The highway is known as the Rodovia Anel Viário José Roberto Magalhães
Teixeira in its entire length.
</item 8>

<item 9>
Tumaraa
Tumaraa is a commune of French Polynesia, an overseas territory of France in the Pacific Ocean. The commune of Tumaraa is located on the island of Raiatea, in
the administrative subdivision of the Leeward Islands, themselves part of the Society Islands. At the 2017 census it had a population of 3,721, making it the
least populous commune on Raiatea.
</item 9>

<item 10>
Tupanatinga
Tupanatinga is a city located in the state of Pernambuco, Brazil. Located at 306 km away from Recife, capital of the state of Pernambuco. Has an estimated (Ibge
2009) population of 19.026 inhabitants.
</item 10>

<item 11>
Camaipi River do Vila Nova River
Camaipi River is a river of Amapá state in Brazil. It is a tributary of the Vila Nova River which in turn is part of the Amazon River system.
</item 11>

<item 12>
Salamansa
Salamansa is a village in the northeastern part of the island of Sao Vicente, Cape Verde. It is situated on the north coast, approximately 5 km northeast of the
city centre of Mindelo. In 2010 its population was 1,179. Salamansa is a fishing village with a long sandy beach.
</item 12>

<item 13>
Beberibe River
Beberibe River is a river located in Pernambuco, Brazil. The river rises in the city of Camaragibe from the confluence of the rivers Araçá and Pacas, and is
23.7 km long. Its drainage basin measures 81 square kilometers and includes the following cities: Recife ( 65% ), Olinda ( 21% ) and Camaragibe ( 14% ). Today,
the main tributaries are the Euclides channel, Malaria channel and Vasco da Gama channel all located in Recife metropolitan area. The Beberibe meets the
Capibaribe River near to the end of Aurora street (Recife city center) to flow into the Atlantic Ocean. The name Beberibe means "where the sugar cane grows".
</item 13>

<item 14>
Bijuesca
Bijuesca is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 109
inhabitants.
</item 14>

<item 15>
Isles of Scilly
The population of all the islands at the 2011 census was 2,203. Scilly forms part of the ceremonial county of Cornwall, and some services are combined with
those of Cornwall. However, since 1890, the islands have had a separate local authority. Since the passing of the Isles of Scilly Order 1930, this authority has
had the status of a county council and today is known as the Council of the Isles of Scilly.
</item 15>

<item 16>
Bordalba
Bordalba is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 92
inhabitants.
</item 16>

<item 17>
Santa Sofía, Boyacá
Santa Sofía is a town and municipality in the Department of Boyacá, part of the subregion of the Ricaurte Province, Colombia. The urban centre of Santa Sofía is
located at an altitude of on the Altiplano Cundiboyacense, with the highest elevated parts of the municipality, that have a páramo ecosystem, reaching . Santa
Sofía borders Moniquirá in the north, Gachantivá in the west, Villa de Leyva in the southeast, Sutamarchán in the south, Saboyá in the southwest, and Puente
Nacional, Santander in the west.
</item 17>

<item 18>
Carreño
Carreño is a municipality in the autonomous community of the Principality of Asturias, Spain. It is bordered by Corvera de Asturias on the west, Gozón on the
north, the Cantabrian Sea on the north and east, and Gijón on the east and south. Its capital is Candás.
</item 18>

<item 19>
Layana
Layana is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 120
inhabitants.
</item 19>

<item 20>
Região das Hortênsias
The Região das Hortênsias, in English "Hydrangea Flower Region", is a tourist destination in the Serra Gaúcha region of the state of Rio Grande do Sul, Brazil.
The cities in this region are: Nova Petrópolis, Gramado, Canela and São Francisco de Paula.
</item 20>

<item 21>
José Pinto Coelho
José de Almeida e Vasconcelos Pinto Coelho (born Lisbon, Campo Grande, 27 September 1960) commonly known just by José Pinto-Coelho, is a Portuguese far-right
and nationalist politician, president of the National Renovator Party (Partido Nacional Renovador) since 2005.
</item 21>

<item 22>
Póvoa de Santa Iria e Forte da Casa
Póvoa de Santa Iria e Forte da Casa is a civil parish in the municipality of Vila Franca de Xira, Portugal. It was formed in 2013 by the merger of the former
parishes Póvoa de Santa Iria and Forte da Casa. The population in 2011 was 40,404, in an area of 9.16 km².
</item 22>

<item 23>
Panora, Iowa
As of the census of 2010, there were 1,124 people, 460 households, and 286 families residing in the city. The population density was 624.4 inhabitants per
square mile (241.1/km2). There were 522 housing units at an average density of 290.0 per square mile (112.0/km2). The racial makeup of the city was 98.5% White,
0.2% African American, 0.4% Asian, 0.1% from other races, and 0.9% from two or more races. Hispanic or Latino of any race were 1.4% of the population.
</item 23>

<item 24>
Guararapes
Guararapes is a municipality near Araçatuba in the state of São Paulo in Brazil. The population is 32,346 (2015 est.) in an area of 956 km². The elevation is
415 m. This place name comes from the Tupi language, meaning "drums".
</item 24>

<item 25>
Miramar, Tamaulipas
Miramar is a city near the southeastern tip of the state of Tamaulipas in Mexico. It is the largest city in the municipality of Altamira and third largest of
the Tampico Metropolitan Area. The city had a 2010 census population of 118,614, the seventh-largest community in the state, having passed Río Bravo since the
previous census.
</item 25>

<item 26>
Diana Bar
Diana Bar is a beach library and gallery in Póvoa de Varzim, Portugal. Before being a public library it was a historic café with the same name. It is located in
the south end of the city's main waterfront avenue, the Banhos Avenue ("Avenida dos Banhos", literally Baths Avenue).
</item 26>

<item 27>
Apulia
It is bordered by the other Italian regions of Molise to the north, Campania to the west, and Basilicata to the southwest. Across the Adriatic and Ionian Seas,
it faces Albania, Bosnia-Herzegovina, Croatia, Greece, and Montenegro. Its capital city is Bari.
</item 27>

<item 28>
Santa Marta de Magasca
Santa Marta de Magasca is a municipality located in the province of Cáceres, Extremadura, Spain. According to the 2006 census (INE), the municipality has a
population of 252 inhabitants.
</item 28>

<item 29>
Cape Verde
Cape Verde ( (listen)) or Cabo Verde ( (listen), ) (Portuguese: Cabo Verde, pronounced [ˈkabu ˈveɾdɨ]), officially the Republic of Cabo Verde, is an island
country spanning an archipelago of 10 volcanic islands in the central Atlantic Ocean. It forms part of the Macaronesia ecoregion, along with the Azores, Canary
Islands, Madeira, and the Savage Isles. In ancient times these islands were referred to as "the Islands of the Blessed" or the "Fortunate Isles". Located 570
kilometres (350 mi) west of the Cape Verde Peninsula off the coast of Northwest Africa, the islands cover a combined area of slightly over 4,000 square
kilometres (1,500 sq mi).
</item 29>

<item 30>
Sobrado, A Pobra de Trives
Sobrado (San Salvador) is a parish in A Pobra de Trives municipality, Ourense province, Galicia region of north-west Spain. It lies towards the north-east of
the province.
</item 30>

<item 31>
Cuevas de San Clemente
Cuevas de San Clemente is a municipality located in the province of Burgos, Castile and León, Spain. According to the 2004 census (INE), the municipality has a
population of 59 inhabitants.
</item 31>

<item 32>
Campestre do Menino Deus
Campestre do Menino Deus ("Campestral of Child God") is a bairro in the District of Sede in the municipality of Santa Maria, in the Brazilian state of Rio
Grande do Sul. It is located in north Santa Maria.
</item 32>

<item 33>
São José dos Campos
São José dos Campos (, meaning Saint Joseph of the Fields) is a major city and the seat of the municipality of the same name in the state of São Paulo, Brazil.
One of the leading industrial and research centers with emphasis in aerospace sciences in Latin America, the city is located in the Paraíba Valley, between the
two most active production and consumption regions in the country, São Paulo ( from the city) and Rio de Janeiro (). It is the main city of the Metropolitan
Region of Vale do Paraíba e Litoral Norte. A native of São José dos Campos is called a "joseense" ().
</item 33>

<item 34>
Portugal
Boars were found recently roaming at night inside large urban areas, like in Setubal. Protected areas of Portugal include one national park (Portuguese: Parque
Nacional), 12 natural parks (Portuguese: Parque Natural), nine natural reserves (Portuguese: Reserva Natural), five natural monuments (Portuguese: Monumento
Natural), and seven protected landscapes (Portuguese: Paisagem Protegida), which include the Parque Nacional da Peneda-Gerês, the Parque Natural da Serra da
Estrela and the Paul d'Arzila.
</item 34>

<item 35>
Brazilian Portuguese
In 1990, the Community of Portuguese Language Countries (CPLP), which included representatives from all countries with Portuguese as the official language,
reached an agreement on the reform of the Portuguese orthography to unify the two standards then in use by Brazil on one side and the remaining
Portuguese-speaking countries on the other. This spelling reform went into effect in Brazil on 1 January 2009. In Portugal, the reform was signed into law by
the President on 21 July 2008 allowing for a 6-year adaptation period, during which both orthographies co-existed. All of the CPLP countries have signed the
reform. In Brazil, this reform has been in force since January 2016. Portugal and other Portuguese-speaking countries have since begun using the new
orthography.
</item 35>

<item 36>
Potes
Potes is a municipality in the autonomous community of Cantabria in Spain. It is the capital of the Comarca of Liébana and is located in the centre of it. It is
bordered to the north by Cillorigo de Liébana, to the west by Camaleño, to the south by Vega de Liébana and to the east by Cabezón de Liébana.
</item 36>

<item 37>
Jirania
Jirania is a small town in Tripura state of India on the banks of river Saidra. It is a nagar panchayat and also the headquarters of Jirania Rural Development
Block. It is located in Sadar sub-divisions of West Tripura district. It has 3 major high schools. Its market is of great importance for the local business and
its sustainence. It lies on the National Highway 44 (Assam-Agartala Highway) of India.
</item 37>

<item 38>
Avoca, Oklahoma
Avoca was a small town in Avoca Township, located in southeastern Pottawatomie County, Oklahoma Territory. The post office was established in 1894 and closed
permanently in 1906.
</item 38>

<item 39>
Paoskoto
Paoskoto (often Paoscoto or Paos Koto) is a village and rural commune in Paoskoto Arrondissement in the Nioro du Rip Department of the Kaolack Region of
Senegal, located near the border with the Gambia.
</item 39>

<item 40>
Vitor Coutinho Flora
Vitor Coutinho Flora, known as Vitor Flora (born 21 February 1990 São Joaquim da Barra) is a Brazilian footballer, who plays as a striker and attacking
midfielder for Araguaia Atlético Clube.
</item 40>

<item 41>
Federalism
Usually, a federation is formed at two levels: the central government and the regions (states, provinces, territories), and little to nothing is said about
second or third level administrative political entities. Brazil is an exception, because the 1988 Constitution included the municipalities as autonomous
political entities making the federation tripartite, encompassing the Union, the States, and the municipalities. Each state is divided into municipalities
(municípios) with their own legislative council (câmara de vereadores) and a mayor (prefeito), which are partly autonomous from both Federal and State
Government. Each municipality has a "little constitution", called "organic law" (lei orgânica). Mexico is an intermediate case, in that municipalities are
granted full-autonomy by the federal constitution and their existence as autonomous entities (municipio libre, "free municipality") is established by the
federal government and cannot be revoked by the states' constitutions. Moreover, the federal constitution determines which powers and competencies belong
exclusively to the municipalities and not to the constituent states. However, municipalities do not have an elected legislative assembly.
</item 41>

<item 42>
Battle of Ponta Delgada
The naval Battle of Ponta Delgada, "Battle of São Miguel" or specifically the "Battle of Vila Franca do Campo" took place on 26 July 1582, off the coast of the
island of São Miguel in the Portuguese archipelago of the Azores, during the War of the Portuguese Succession. A combined corsair expedition, mainly French (an
Anglo-French fleet with Portuguese forces included), sailed against a Spanish naval force made up of Portuguese and Castilian ships, to preserve control of the
Azores under pretender António, Prior of Crato and to defend the islands from incorporation into the Iberian Union—the largest French force sent overseas before
the age of Louis XIV.
</item 42>

<item 43>
Galicia (Spain)
Being located on the Atlantic coastline, Galicia has a very mild climate for the latitude and the marine influence affects most of the province to various
degrees. In comparison to similar latitudes on the other side of the Atlantic, winters are exceptionally mild, with consistently heavy rainfall. Snow is rare
due to temperatures rarely dropping below freezing. The warmest coastal station of Pontevedra has a yearly mean temperature of 14.8 °C (58.6 °F). Ourense
located somewhat inland is only slightly warmer with 14.9 °C (58.8 °F). Due to its exposed north-westerly location, the climate is still very cool by Spanish
standards. In coastal areas summers are temperered, averaging around 25 °C (77 °F) in Vigo. Temperatures are further cooler in A Coruña, with a subdued 22.8 °C
(73.0 °F) normal. Temperatures do however soar in inland areas such as Ourense, where days above 30 °C (86 °F) are very regular.
</item 43>

<item 44>
Portugal
Portuguese is the official language of Portugal. Portuguese is a Romance language that originated in what is now Galicia and Northern Portugal, originating from
Galician-Portuguese, which was the common language of the Galician and Portuguese people until the independence of Portugal. Particularly in the North of
Portugal, there are still many similarities between the Galician culture and the Portuguese culture. Galicia is a consultative observer of the Community of
Portuguese Language Countries. According to the Ethnologue of Languages, Portuguese and Spanish have a lexical similarity of 89% - educated speakers of each
language can communicate easily with one another.
</item 44>

<item 45>
Portimão Airport
Portimão Airport is a small airport in "Montes de Alvor", near the city of Portimão in Algarve, Portugal. The airport has one single short asphalt runway in the
11/29 direction and is mainly used by general aviation, with parachuting being common from the airfield.
</item 45>

<item 46>
Roberto Irineu Marinho
Roberto Irineu Marinho was born in Rio de Janeiro, RJ, the eldest son of three of the late Roberto Marinho.
</item 46>

<item 47>
Pedra Azul
Pedra Azul (Portuguese for "blue stone") is a Brazilian municipality in the state of Minas Gerais, located in the northeast of the state, in the Jequitinhonha
River valley region. The population in 2007 was 24,851 in a total area of 1,619 km².
</item 47>

<item 48>
Gouveia, Minas Gerais
Gouveia is a Brazilian municipality located in the center of the state of Minas Gerais. Its population was 11,569 living in a total area of 874 km². The city
belongs to the statistical mesoregion of Jequitinhonha and to the statistical microregion of Diamantina. It became a municipality in 1953.
</item 48>

<item 49>
Nova Aliança
Nova Aliança is a municipality in the state of São Paulo, Brazil. The population is 6,555 (2015 est.) in an area of 217.5 km². Nova Aliança belongs to the
Mesoregion of São José do Rio Preto.
</item 49>

<item 50>
Redenção, Ceará
Redenção is a municipality in the state of Ceará, in the Northeast region of Brazil. located 55 km away from Fortaleza, the capital of the state. Redenção in
Portuguese means redemption, and the city has this name because it was the first city in Brazil that abolished its slaves.
</item 50>

<item 51>
José Antunes Sobrinho
The city has a unique status in Brazil, as it is an administrative division rather than a legal municipality like other cities in Brazil. The name 'Brasília' is
commonly used as a synonym for the Federal District through synecdoche; However, the Federal District is composed of 31 administrative regions, only one of
which is Brasília proper, with a population of 209,926 in a 2011 survey; Demographic publications generally do not make this distinction and list the population
of Brasília as synonymous with the population of the Federal District, considering the whole of it as its metropolitan area. The city was one of the main host
cities of the 2014 FIFA World Cup. Additionally, Brasília hosted the 2013 FIFA Confederations Cup.
</item 51>

<item 52>
Vero Beach, Florida
City of Vero Beach, Florida City Nickname (s): Hibiscus City Motto (s): Where the Tropics Begin Location in Indian River County and the state of Florida Vero
Beach Location in the United States Vero Beach Vero Beach (the US) Show map of Florida Show map of the US Show all Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿
27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿ 27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Country United States State
Florida County Indian River Settled 1870 Incorporated (Vero) 1919 Incorporated (Vero Beach) 1925 Government Type Commission - Manager Area City 13.34 sq mi
(34.56 km) Land 11.44 sq mi (29.63 km) Water 1.91 sq mi (4.93 km) 14.
</item 52>

<item 53>
Tejerina
Tejerina is a village situated in the north of Spain, which belongs to the León province and to the Prioro municipality, which also forms part of the Riaño
shire.
</item 53>

<item 54>
Vero Beach South, Florida
Vero Beach South is a census-designated place (CDP) in Indian River County, Florida, United States. The population was 23,092 at the 2010 census. It is part of
the Sebastian–Vero Beach Metropolitan Statistical Area.
</item 54>

<item 55>
Navardún
Navardún is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 54
inhabitants.
</item 55>

<item 56>
São Pedro de Alva e São Paio do Mondego
São Pedro de Alva e São Paio do Mondego is a civil parish in the municipality of Penacova, Portugal. It was formed in 2013 by the merger of the former parishes
São Pedro de Alva and São Paio do Mondego. The population in 2011 was 1,818, in an area of 37.94 km².
</item 56>

<item 57>
Ipiguá
Ipiguá is a municipality in the state of São Paulo, Brazil. The population is 5,022 (2015 est.) in an area of 136 km². Ipiguá is located 20 km from São José do
Rio Preto. The municipality belongs to the Microregion of São José do Rio Preto.
</item 57>

<item 58>
Freixo Bridge
The Freixo Bridge () which was inaugurated in 1995 is a Portuguese bridge over the Douro river, connecting Vila Nova de Gaia and Porto. The purpose of its
construction was to create an alternative to Arrábida and D. Luis I bridges. The designers of he bridge are António Reis and Daniel de Sousa. The bridge with
total length of 705 m has 8 spans.
</item 58>

<item 59>
Paea
Paea is a commune in the suburbs of Papeete in French Polynesia, an overseas territory of France in the southern Pacific Ocean. Paea is located on the island of
Tahiti, in the administrative subdivision of the Windward Islands, themselves part of the Society Islands. At the 2017 census it had a population of 13,021.
</item 59>

<item 60>
Centro Social Deportivo Barber
Sport Voetbal Centro Social Deportivo Barber is a Curaçao football team located in WestPunt municipality Barber, and playing in the Curaçao League First
Division.
</item 60>

<item 61>
Xexéu
Xexéu is a city in Pernambuco, Brazil. It is located in Zona da mata Pernambucana from the state capital Recife.
</item 61>

<item 62>
São José dos Quatro Marcos
São José dos Quatro Marcos is a municipality in the state of Mato Grosso in the Central-West Region of Brazil.
</item 62>

<item 63>
Monastery of Aguas Vivas
The Monastery of Santa María de Aguas Vivas, located in the municipality of Carcaixent (Valencia), Spain, is a religious building dating back to the 13th
century.
</item 63>

<item 64>
Pola de Siero
Pola de Siero (in Asturian and as official name La Pola Siero, and also known as La Pola colloquially) is a town in the autonomous community of Asturias on the
north coast of the Kingdom of Spain. It is the administrative capital of the municipality (concejo) of Siero. Pola de Siero is located in the centre of
Asturias, approximately 16 km east of the regional Capital Oviedo and 16 km south of Gijón.
</item 64>

<item 65>
Gmina Pabianice
Gmina Pabianice is a rural gmina (administrative district) in Pabianice County, Łódź Voivodeship, in central Poland. Its seat is the town of Pabianice, although
the town is not part of the territory of the gmina.
</item 65>

<item 66>
Santo Antônio da Alegria
Santo Antônio da Alegria is a municipality in the northern part of the state of São Paulo in Brazil. The population is 6,739 (2015 est.) in an area of 310.29
km². The elevation is 791 m. A neighboring municipality is São Sebastião do Paraíso in Minas Gerais to the northeast.
</item 66>

<item 67>
Barizo
Barizo is a fishing town in the northern part of Spain, specifically along the Costa da Morte in the province of A Coruña in the autonomous region of Galicia.
</item 67>

<item 68>
Amaimo
Amaimo is an autonomous rural town located in Imo State, southeastern Nigeria. It is located near the city of Owerri. Amaimo is located in the North East of
Ikeduru Local Government Area. It is bounded on the North by Ehime in Mbano LGA, on the South and East by Ugiri-Ike and Ahiazu in Mbaise; on the North-West by
Inyishi and Eziama in Ikeduru LGA and on the South-West by Amakaohia Ikeduru.
</item 68>

<item 69>
Pulo, Cabuyao
Barangay Pulo (PSGC: 043404013) is one of the eighteen (18) urbanized barangays comprising the city of Cabuyao in the province of Laguna, Philippines. It lies
for about 3 kilometers away from the city proper of Cabuyao and is situated along the national highway. According to the 2010 Census, it has a population of
15,124 inhabitants (grew from 13,193 in Census 2007), making it ranked as the 6th largest barangay in Cabuyao when it comes to population.
</item 69>

<item 70>
Estádio do Arruda
Estádio José do Rego Maciel, also known as Estádio do Arruda, is a multi-purpose stadium in Recife, Brazil. It is currently used mostly for football matches.
The stadium was built in 1972 and is able to hold 60,044 spectators. Estádio do Arruda is owned by Santa Cruz Futebol Clube. The stadium is named after José do
Rego Maciel, who was Recife's mayor between 1952 and 1955.
</item 70>

<item 71>
José Antunes Sobrinho
In the original city plan, the interstate buses should also stop at the Central Station. Because of the growth of Brasília (and corresponding growth in the bus
fleet), today the interstate buses leave from the older interstate station (called Rodoferroviária), located at the western end of the Eixo Monumental. The
Central Bus Station also contains a main metro station. A new bus station was opened in July 2010. It is on Saída Sul (South Exit) near Parkshopping Mall and
with its metro station, and it's also an inter-state bus station, used only to leave the Federal District.
</item 71>

<item 72>
Moorea-Maiao
Moorea-Maiao is a commune of French Polynesia, an overseas territory of France in the Pacific Ocean. The commune is in the administrative subdivision of the
Windward Islands. At the 2017 census it had a population of 17,816.
</item 72>

<item 73>
Portugal
The Bologna process has been adopted, since 2006, by Portuguese universities and poly-technical institutes. Higher education in state-run educational
establishments is provided on a competitive basis, a system of numerus clausus is enforced through a national database on student admissions. However, every
higher education institution offers also a number of additional vacant places through other extraordinary admission processes for sportsmen, mature applicants
(over 23 years old), international students, foreign students from the Lusosphere, degree owners from other institutions, students from other institutions
(academic transfer), former students (readmission), and course change, which are subject to specific standards and regulations set by each institution or course
department. Most student costs are supported with public money. However, with the increasing tuition fees a student has to pay to attend a Portuguese state-run
higher education institution and the attraction of new types of students (many as part-time students or in evening classes) like employees, businessmen,
parents, and pensioners, many departments make a substantial profit from every additional student enrolled in courses, with benefits for the college or
university's gross tuition revenue and without loss of educational quality (teacher per student, computer per student, classroom size per student, etc.).
</item 73>

<item 74>
Rodovia dos Imigrantes
Rodovia dos Imigrantes (official designation SP‑160) is a highway in the state of São Paulo, Brazil. The highway connects the city of São Paulo to the Atlantic
coast and with the seaside cities of São Vicente and Praia Grande. It follows the route of Rodovia Anchieta and is also one of Brazil's busiest highways,
especially on weekends.
</item 74>

<item 75>
Ilha Solteira Dam
The Ilha Solteira Dam is an embankment dam on the Paraná River near Ilha Solteira in São Paulo, Brazil. It was constructed between 1967 and 1973 for
hydroelectric power production, flood control and navigation.
</item 75>

<item 76>
Canhotinho
Canhotinho ("Little Left-handed") is a city located in the state of Pernambuco, Brazil. Located at 223 km away from Recife, capital of the state of Pernambuco.
Has an estimated (Ibge 2009) population of 24.381 inhabitants.
</item 76>

<item 77>
Galicia (Spain)
In the 3rd century it was made a province, under the name Gallaecia, which included also northern Portugal, Asturias, and a large section of what today is known
as Castile and León.
</item 77>

<item 78>
Santa Cruz de Moya
Santa Cruz de Moya is a municipality located in the province of Cuenca, Castile-La Mancha, Spain. According to the 2004 census (INE), the municipality has a
population of 423 inhabitants.
</item 78>

<item 79>
Villa Celiera
Villa Celiera is a "comune" and town in the province of Pescara in the Abruzzo region of Italy. It is located in the Gran Sasso e Monti della Laga National
Park. The economy is based on agriculture (potatoes, cereals) and animal husbandry. The town mayor is Domenico Vespa.
</item 79>

<item 80>
Guijo de Santa Bárbara
Guijo de Santa Bárbara is a municipality located in the province of Cáceres, Extremadura, Spain. According to the 2005 census (INE), the municipality has a
population of 429 inhabitants.
</item 80>

<item 81>
A Coruña Airport
A Coruña Airport , formerly known as Alvedro Airport, is the airport serving the Galician city of A Coruña in northwestern Spain. The airport is located in the
municipality of Culleredo, approximately from the city center. It is a part of the network of airports managed by Aena, a Spanish state-owned company
responsible for airport management. Air traffic control is provided by Ferronats. In 2014, 988,834 passengers used the airport.
</item 81>

<item 82>
Paguate, New Mexico
Paguate is a census-designated place (CDP) in Cibola County, New Mexico, United States. The population was 421 at the 2010 census.
</item 82>

<item 83>
Isuerre
Isuerre is a municipality located in the province of Zaragoza, in Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 53
inhabitants.
</item 83>

<item 84>
Villas, Florida
Villas is a census designated place (CDP) in Lee County, Florida, United States. The population was 11,346 at the 2000 census. It is part of the Cape Coral-Fort
Myers, Florida Metropolitan Statistical Area.
</item 84>

<item 85>
Sant Martí d'Empúries
Sant Martí d'Empúries is an entity of the town of L'Escala. It is located next to the ruins of Empúries or Empòrion. Ancient Greeks established the settlement
in the 6th century BC. It was the county seat until 1079 Empúries moved to Castelló d'Empúries place less exposed to attack.
</item 85>

<item 86>
Bermillo de Sayago
Bermillo de Sayago () is a municipality located in the province of Zamora, Castile and León, Spain. According to the 2009 census (INE), the municipality has a
population of 1,259 inhabitants. It works as the territorial capital of Sayago, leading this comarca but with no official status. Its central position and the
fact of a clearly higher population have given the town this role. Furthermore, the municipalities association "Sayagua" has its headquarters in Bermillo. This
organization is a "mancomunidad" that supplies services like recycling or water through the "comarca" of Sayago that could not be afforded by the so-little
towns in the area.
</item 86>

<item 87>
Piedratajada
Piedratajada (Piedratallada or Pietallada), is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the
municipality has a population of 168 inhabitants.
</item 87>

<item 88>
Santiago de Cassurrães e Póvoa de Cervães
Santiago de Cassurrães e Póvoa de Cervães is a civil parish in the municipality of Mangualde, Portugal. It was formed in 2013 by the merger of the former
parishes Santiago de Cassurrães and Póvoa de Cervães. The population in 2011 was 1,414, in an area of 30.03 km².
</item 88>

<item 89>
São José do Mantimento
São José do Mantimento is a Brazilian municipality located in the state of Minas Gerais. The city belongs to the mesoregion of Zona da Mata and to the
microregion of Manhuaçu.
</item 89>

<item 90>
Tancredo Neves, Santa Maria
Tancredo Neves ("Tancredo Neves - Brazilian President") is a bairro in the District of Sede in the municipality of Santa Maria, in the Brazilian state of Rio
Grande do Sul. It is located in west Santa Maria.
</item 90>

<item 91>
Portugal
Despite the fact that humans have occupied the territory of Portugal for thousands of years, something still remains of the original vegetation. In Gerês both
deciduous and coniferous forests can be found, an extremely rare worldwide mature mediterranean forest remain in some parts of the Arrábida mountain and a
subtropical laurissilva forest, dating back to the Tertiary period, covers its largest continuous area in the world in the Madeira main island. Due to the human
population decrease and rural exodus, Pyrenean oak and other local native trees are colonizing many abandoned areas. Boar, Iberian red deer, roe deer, Iberian
wild goat, for example, are reported to be expanding greatly, during the last decades. Boars were found recently roaming at night inside large urban areas, like
in Setubal.
</item 91>

<item 92>
Pinellas County, Florida
Pinellas County is a county located in the state of Florida. As of the 2010 census, the population was 916,542. The county is part of the Tampa -- St.
Petersburg -- Clearwater, Florida Metropolitan Statistical Area. Clearwater is the county seat, and St. Petersburg is the largest city.
</item 92>

<item 93>
Vila Franca de Xira
Vila Franca de Xira () is a municipality in the Lisbon District in Portugal. The population in 2011 was 136,886, in an area of 318.19 km². Situated on both
banks of the Tagus River, 32 km north-east of the Portuguese capital Lisbon, settlement in the area dates back to neolithic times, as evidenced by findings in
the Cave of Pedra Furada. Vila Franca de Xira is said to have been founded by French followers of Portugal's first king, Afonso Henriques, around 1200.
</item 93>

<item 94>
Greater Metropolitan Area of Minho
Greater Metropolitan Area of Minho () is a former administrative division in Portugal. Founded in 2004, it consisted of 12 municipalities in the north of the
country: Amares, Barcelos, Braga, Cabeceiras de Basto, Fafe, Guimarães, Póvoa de Lanhoso, Terras de Bouro, Vieira do Minho, Vila Nova de Famalicão, Vila Verde
and Vizela, all of them part of the former Braga District. It was disbanded in 2009, when the intermunicipal communities Ave and Cávado were formed.
</item 94>

<item 95>
Ives Estates, Florida
Ives Estates is a census-designated place (CDP) in Miami-Dade County, Florida, United States. The population was 17,586 at the 2000 census.
</item 95>

<item 96>
Urriés
Urriés is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 59
inhabitants.
</item 96>

<item 97>
Santo Antônio Dam
The Santo Antônio Dam is a hydroelectric dam on the Madeira River southwest of Porto Velho in the state of Rondônia, Brazil. The dam's run-of-the-river
hydroelectric power station have 50 turbines each rated at 71.6 MW resulting in a total installed capacity of 3,580 MW. The first unit began commercial
production in March 2012, and as of June 2015 a total of 32 units were operational. Last 6 units went online in December 2016. Most of the power will be
exported to south-eastern Brazil via the Rio Madeira HVDC system.
</item 97>

<item 98>
Aldealengua de Santa María
Aldealengua de Santa María is a municipality located in the province of Segovia, Castile and León, Spain. According to the 2004 census (INE), the municipality
has a population of 78 inhabitants.
</item 98>

<item 99>
Petriș
Petriș () is a commune in Arad County, Romania, is situated in the contact zone of Mureș Couloir with Metaliferi Mountains. The administrative territory of the
commune is approximately 13,100 ha. It is composed of six villages: Corbești ("Maroshollód"), Ilteu ("Iltő"), Obârșia ("Óborsa"), Petriș (situated at 106 km
from Arad), Roșia Nouă ("Rósa") and Seliște ("Marosszeleste").
</item 99>

<item 100>
Os Nossos Dias
A popular soap opera (or telenovela) in Portugal running from 2013 to present, "Os Nossos Dias" follows the daily lives of its many characters. Among the
typical soap opera-esque romances featured in the show, significant social-awareness issues have also been featured, i.e., domestic violence, living with HIV,
and homophobia. Despite the thoughtful, progressive, and socially responsible scripts and production of "Os Nossos Dias", in 2015, RTP (the national television
station airing the show), garnered widespread international criticism for censoring two scenes showing two of the major male characters, portrayed by Duarte
Gomes and Sisley Dias, kissing as part of a major 'coming out' gay storyline.
</item 100>
=== END ITEM id=4106b7b46a01407a ===

=== ITEM id=c1461e9a23726274 ===
Gold sentences and facts:
Sentence 0: A largely self-educated artist, Paul Kane grew up in Toronto (then known as York) and trained himself by copying European masters on a "Grand Tour" study trip through Europe. He undertook two voyages through the Canadian northwest in 1845 and from 1846 to 1848. The first trip took him from Toronto to Sault Ste. Marie and back. Having secured the support of the Hudson's Bay Company, he set out on a second, much longer voyage from Toronto across the Rocky Mountains to Fort Vancouver and Fort Victoria.
  Fact 0.0: Paul Kane was a largely self-educated artist.
  Fact 0.1: Paul Kane grew up in Toronto, then known as York.
  Fact 0.2: Paul Kane trained himself by copying European masters.
  Fact 0.3: Paul Kane trained himself on a 'Grand Tour' study trip through Europe.
  Fact 0.4: Paul Kane undertook two voyages through the Canadian northwest, in 1845 and from 1846 to 1848.
  Fact 0.5: The first Paul Kane trip took him from Toronto to Sault Ste. Marie and back.
  Fact 0.6: Paul Kane secured the support of the Hudson's Bay Company.
  Fact 0.7: Having secured that support, Paul Kane set out on a second, much longer voyage from Toronto.
  Fact 0.8: The second voyage of Paul Kane crossed the Rocky Mountains to Fort Vancouver and Fort Victoria.
Sentence 1: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
  Fact 1.0: Casa Loma (Spanish for 'Hill House') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada.
  Fact 1.1: Casa Loma is now a historic house museum and landmark.
  Fact 1.2: Casa Loma was constructed from 1911 to 1914.
  Fact 1.3: Casa Loma was constructed as a residence for financier Sir Henry Pellatt.
  Fact 1.4: The architect of Casa Loma was E. J. Lennox.
  Fact 1.5: E. J. Lennox designed several other city landmarks.
  Fact 1.6: Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
Sentence 2: Scene in the Northwest: Portrait of John Henry Lefroy, also known as The Surveyor, is a painting by Paul Kane circa 1845. It sold at auction in 2002 for C$5.1 million, making it the most expensive Canadian painting ever sold at that time. It was purchased by media magnate Ken Thomson, who donated it to the Art Gallery of Ontario. The painting depicts British explorer John Henry Lefroy on his successful expedition to map the Magnetic North Pole.
  Fact 2.0: Scene in the Northwest: Portrait of John Henry Lefroy, also known as The Surveyor, is a painting by Paul Kane circa 1845.
  Fact 2.1: The painting sold at auction in 2002 for C$5.1 million.
  Fact 2.2: The painting was the most expensive Canadian painting ever sold at that time.
  Fact 2.3: The painting was purchased by media magnate Ken Thomson.
  Fact 2.4: Ken Thomson donated the painting to the Art Gallery of Ontario.
  Fact 2.5: The painting depicts British explorer John Henry Lefroy.
  Fact 2.6: The painting depicts Lefroy on his successful expedition to map the Magnetic North Pole.

Retrieved items:
<item 1>
Church of St. Leodegar (Lucerne)
The Church of St. Leodegar (German: St. Leodegar im Hof or Hofkirche St. Leodegar) is a Roman Catholic church in the city of Lucerne, Switzerland. It was built
in parts from 1633 to 1639 on the foundation of the Roman basilica which had burnt in 1633. This church was one of the few built north of the Alps during the
Thirty Years War and one of the largest art history rich churches of the German late renaissance period.
</item 1>

<item 2>
Fonthill (house)
Fonthill, also known as Fonthill Castle, was the home of the American archeologist and tile maker Henry Chapman Mercer, in Doylestown, Pennsylvania.
</item 2>

<item 3>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
</item 3>

<item 4>
Scene in the Northwest: Portrait of John Henry Lefroy
Scene in the Northwest: Portrait of John Henry Lefroy, also known as The Surveyor, is a painting by Paul Kane circa 1845. It sold at auction in 2002 for C$5.1
million, making it the most expensive Canadian painting ever sold at that time. It was purchased by media magnate Ken Thomson, who donated it to the Art Gallery
of Ontario. The painting depicts British explorer John Henry Lefroy on his successful expedition to map the Magnetic North Pole.
</item 4>

<item 5>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 5>

<item 6>
Casa Loma
Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum
and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other
city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
</item 6>

<item 7>
Terringzean Castle, East Ayrshire
Terringzean Castle, also Taringzean, pronounced 'Tringan', is a Category B listed castle ruin lying above the River Lugar and the Terringzean Holm in the
policies of Dumfries House, Parish of Cumnock, Scotland. The name Craufordstone or Craufurdstoun, has also been used, echoing that it and these lands originally
belonged to the Crawfords, as did Lefnoreis Castle or Lochnorris Castle which once stood near the site of the Dumfries House stables.
</item 7>

<item 8>
Edwin Lutyens
Sir Edwin Landseer Lutyens, (; ; 29 March 1869 – 1 January 1944) was an English architect known for imaginatively adapting traditional architectural styles to
the requirements of his era. He designed many English country houses, war memorials and public buildings. In his biography, the writer Christopher Hussey wrote,
"In his lifetime (Lutyens) was widely held to be our greatest architect since Wren if not, as many maintained, his superior". The architectural historian Gavin
Stamp described him as "surely the greatest British architect of the twentieth (or of any other) century".
</item 8>

<item 9>
A Winter Scene with Skaters near a Castle
A Winter Scene with Skaters near a Castle is an oil-on-oak painting undertaken between 1608 and 1609 by the Dutch artist Hendrick Avercamp.
</item 9>

<item 10>
Pidhirtsi Castle
Pidhirtsi Castle (; ) is a residential castle-fortress located in the village of Pidhirtsi in Lviv Oblast (province) western Ukraine, located eighty kilometers
east of Lviv. It was constructed by Guillaume Le Vasseur de Beauplan between 1635–1640 by order of the Polish-Lithuanian Commonwealth's Grand Crown Hetman
Stanisław Koniecpolski, on the place of the older fortress. The castle was then part of the Kingdom of Poland and it is regarded as the most valuable of
palace-garden complexes in the eastern borderlands (Kresy Wschodnie) of the former Polish-Lithuanian Commonwealth.
</item 10>
=== END ITEM id=c1461e9a23726274 ===

=== ITEM id=ea832db279113b16 ===
Gold sentences and facts:
Sentence 0: True Grit is a 1969 American western film. It is the first film adaptation of Charles Portis' 1968 novel of the same name. The screenplay was written by Marguerite Roberts. The film was directed by Henry Hathaway and starred Kim Darby as Mattie Ross and John Wayne as U.S. Marshal Rooster Cogburn. Wayne won his only Academy Award for his performance in this film and reprised his role for the 1975 sequel Rooster Cogburn.
  Fact 0.0: True Grit is a 1969 American western film.
  Fact 0.1: True Grit is the first film adaptation of Charles Portis' 1968 novel of the same name.
  Fact 0.2: The screenplay of True Grit was written by Marguerite Roberts.
  Fact 0.3: True Grit was directed by Henry Hathaway.
  Fact 0.4: True Grit starred Kim Darby as Mattie Ross.
  Fact 0.5: True Grit starred John Wayne as U.S. Marshal Rooster Cogburn.
  Fact 0.6: John Wayne won his only Academy Award for his performance in True Grit.
  Fact 0.7: John Wayne reprised his role as Rooster Cogburn for the 1975 sequel Rooster Cogburn.
Sentence 1: Rooster Cogburn is a 1975 American Western adventure film directed by Stuart Millar and starring John Wayne (in his penultimate film), reprising his role as U.S. Marshal Reuben J. "Rooster" Cogburn, and Katharine Hepburn. Written by Martha Hyer, based on the character Rooster Cogburn created by Charles McColl Portis in his 1968 western novel "True Grit", the film is about an aging one-eyed lawman whose badge was recently suspended for a string of routine arrests that ended in bloodshed. To earn back his badge, he is tasked with bringing down a ring of bank robbers that has hijacked a wagon shipment of nitroglycerin. He is helped by a spinster searching for her father's killer. "Rooster Cogburn" is a sequel to the 1969 film "True Grit".
  Fact 1.0: Rooster Cogburn is a 1975 American Western adventure film.
  Fact 1.1: Rooster Cogburn was directed by Stuart Millar.
  Fact 1.2: Rooster Cogburn stars John Wayne in his penultimate film.
  Fact 1.3: John Wayne reprises his role as U.S. Marshal Reuben J. 'Rooster' Cogburn in Rooster Cogburn.
  Fact 1.4: Rooster Cogburn stars Katharine Hepburn.
  Fact 1.5: Rooster Cogburn was written by Martha Hyer.
  Fact 1.6: Rooster Cogburn is based on the character Rooster Cogburn created by Charles McColl Portis in his 1968 western novel 'True Grit'.
  Fact 1.7: In Rooster Cogburn, an aging one-eyed lawman's badge was recently suspended for a string of routine arrests that ended in bloodshed.
  Fact 1.8: The lawman in Rooster Cogburn must earn back his badge.
  Fact 1.9: To earn back his badge, the lawman is tasked with bringing down a ring of bank robbers.
  Fact 1.10: The ring of bank robbers has hijacked a wagon shipment of nitroglycerin.
  Fact 1.11: The lawman in Rooster Cogburn is helped by a spinster searching for her father's killer.
  Fact 1.12: Rooster Cogburn is a sequel to the 1969 film True Grit.

Retrieved items:
<item 1>
Candy Coburn
Candy Coburn is an American national performing country music artist who has shared the stage with many notable artists, including Brooks and Dunn, Kellie
Pickler, Montgomery Gentry, Blake Shelton, Miranda Lambert, Gary Allan, Josh Turner, Lady Antebellum and others. Scheduled to release her third album in 2010,
Candy's most notable contribution to music so far has been her song, "Pink Warrior."
</item 1>

<item 2>
Tales of the Texas Rangers
Tales of the Texas Rangers is a 20th century Western old-time radio and television police procedural drama which originally aired on NBC Radio from 1950 to 1952
and later on CBS Television from 1955 to 1958. Film star Joel McCrea voiced the radio version as the fictitious Texas Ranger Jace Pearson, who uses the latest
scientific techniques to identify criminals. His faithful horse, Charcoal (or "Charky"), helps Pearson to track down the culprits. The radio shows, some of
which are available on the Internet, are reenactments of actual Texas Ranger cases.
</item 2>

<item 3>
Clancy Brown
Clarence J. ``Clancy ''Brown III (born January 5, 1959) is an American actor and voice actor known for his roles as the Kurgan in the fantasy film Highlander
(1986), Captain Byron Hadley in the prison drama film The Shawshank Redemption (1994) and Brother Justin Crowe in the television series Carnivàle (2003 --
2005). Brown has also provided his voice to many films, television series, and video games, including Lex Luthor in various media, Doctor Neo Cortex in the
Crash Bandicoot video game series, and Mr. Krabs in the animated series SpongeBob SquarePants.
</item 3>

<item 4>
Rooster Cogburn (film)
Rooster Cogburn is a 1975 American Western adventure film directed by Stuart Millar and starring John Wayne (in his penultimate film), reprising his role as
U.S. Marshal Reuben J. "Rooster" Cogburn, and Katharine Hepburn. Written by Martha Hyer, based on the character Rooster Cogburn created by Charles McColl Portis
in his 1968 western novel "True Grit", the film is about an aging one-eyed lawman whose badge was recently suspended for a string of routine arrests that ended
in bloodshed. To earn back his badge, he is tasked with bringing down a ring of bank robbers that has hijacked a wagon shipment of nitroglycerin. He is helped
by a spinster searching for her father's killer. "Rooster Cogburn" is a sequel to the 1969 film "True Grit".
</item 4>

<item 5>
True Grit (1969 film)
Frank Ross (John Pickard) is murdered by his hired hand, Tom Chaney (Jeff Corey). Ross's young daughter, Mattie (Kim Darby), travels to Fort Smith, Arkansas,
where she hires aging U.S. Marshal Reuben ``Rooster ''J. Cogburn (John Wayne) to bring Chaney in, raising his fee by shrewdly horse trading with Colonel
Stonehill (Strother Martin). Mattie has heard that Cogburn has`` true grit.'' She gives him a payment to track and capture Chaney, who has taken up with outlaw
``Lucky ''Ned Pepper (Robert Duvall) in Indian Territory (modern - day Oklahoma).
</item 5>

<item 6>
Scott Cooley
Scott Cooley (1845 – June 1876) was an Old West Texas Ranger and later outlaw, best known for his association with gunman Johnny Ringo.
</item 6>

<item 7>
True Grit (1969 film)
True Grit is a 1969 American western film. It is the first film adaptation of Charles Portis' 1968 novel of the same name. The screenplay was written by
Marguerite Roberts. The film was directed by Henry Hathaway and starred Kim Darby as Mattie Ross and John Wayne as U.S. Marshal Rooster Cogburn. Wayne won his
only Academy Award for his performance in this film and reprised his role for the 1975 sequel Rooster Cogburn.
</item 7>

<item 8>
George Coe
George Coe (May 10, 1929 -- July 18, 2015) was an American stage, film and television actor and voice artist. He did voice - over work in video games, movies
and TV shows. He was a cast member for the first season of Saturday Night Live and voiced Woodhouse in Archer.
</item 8>

<item 9>
Walker, Texas Ranger
Name Portrayed by Occupation Seasons Pilot 5 6 7 8 Cordell Walker Chuck Norris Texas Ranger Main James Trivette Clarence Gilyard Texas Ranger Main Alexandra
Cahill Sheree J. Wilson Assistant District Attorney Main CD Parker Gailard Sartain former Texas Ranger, bar owner Main Noble Willingham Main Raymond Firewalker
Floyd Westerman, Apesanahkwat Walker's uncle Main Guest Trent Malloy Jimmy Wlcek karate instructor, private detective Recurring Main Carlos Sandoval Marco
Sanchez police detective Recurring Main Francis Gage Judson Mills Texas Ranger Main Sydney Cooke Nia Peeples Texas Ranger Main
</item 9>

<item 10>
True Grit (2010 film)
True Grit is a 2010 American Revisionist Western film directed, written, produced, and edited by the Coen brothers and executively produced by Steven Spielberg.
It is the second adaptation of Charles Portis' 1968 novel of the same name, which was previously released in 1969 starring John Wayne and Glen Campbell. This
version stars Hailee Steinfeld as Mattie Ross and Jeff Bridges as Deputy U.S. Marshal Reuben J. "Rooster" Cogburn, along with Matt Damon, Josh Brolin, and Barry
Pepper.
</item 10>
=== END ITEM id=ea832db279113b16 ===

=== ITEM id=de44566faac1a682 ===
Gold sentences and facts:
Sentence 0: Venice Italian: Venezia Comune Comune di Venezia A collage of Venice: at the top left is the Piazza San Marco, followed by a view of the city, then the Grand Canal, and (smaller) the interior of La Fenice and, finally, the Island of San Giorgio Maggiore. Flag Venice Location of Venice in Veneto Venice Venice (Italy) Venice Venice (Europe) Show map of Veneto Show map of Italy Show map of Europe Show all Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N 12.33583 ° E ﻿ / 45.43750; 12.33583 Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N 12.33583 ° E ﻿ / 45.43750; 12.33583 Country Italy Region Veneto Metropolitan city Venice (VE) Frazioni Chirignago, Favaro Veneto, Mestre, Marghera, Murano, Burano, Giudecca, Lido, Zelarino Government Mayor Luigi Brugnaro (independent) Area Total 414.57 km (160.07 sq mi) Elevation 1 m (3 ft) Population (2018) Total 260,897 Density 630 / km (1,600 / sq mi) Demonym (s) (it) Veneziano, pl. Veneziani (en) Venetian, pl. Venetians Time zone UTC + 1 (CET) Summer (DST) UTC + 2 (CEST) Postal code 30100 Dialing code 041 ISTAT code 027042 Patron saint St. Mark the Evangelist Saint day 25 April Website Official website
  Fact 0.0: Venice's official name in Italian is Comune di Venezia.
  Fact 0.1: The collage of Venice shows Piazza San Marco at the top left.
  Fact 0.2: The collage shows a view of the city after Piazza San Marco.
  Fact 0.3: The collage shows the Grand Canal.
  Fact 0.4: The collage shows the interior of La Fenice.
  Fact 0.5: The collage shows the Island of San Giorgio Maggiore.
  Fact 0.6: Venice is located in the region of Veneto.
  Fact 0.7: Venice is in the metropolitan city of Venice (VE).
  Fact 0.8: Venice's frazioni include Chirignago, Favaro Veneto, Mestre, Marghera, Murano, Burano, Giudecca, Lido and Zelarino.
  Fact 0.9: Venice's mayor is Luigi Brugnaro, who is independent.
  Fact 0.10: Venice's total area is 414.57 km (160.07 sq mi).
  Fact 0.11: Venice's elevation is 1 m (3 ft).
  Fact 0.12: Venice's population in 2018 was 260,897.
  Fact 0.13: Venice's density is 630 per km (1,600 per sq mi).
  Fact 0.14: The Italian demonym for Venice is Veneziano, plural Veneziani.
  Fact 0.15: The English demonym for Venice is Venetian, plural Venetians.
  Fact 0.16: Venice is in the UTC+1 (CET) time zone.
  Fact 0.17: Venice observes summer daylight saving time of UTC+2 (CEST).
  Fact 0.18: Venice's postal code is 30100.
  Fact 0.19: Venice's dialing code is 041.
  Fact 0.20: Venice's ISTAT code is 027042.
  Fact 0.21: Venice's patron saint is St. Mark the Evangelist.
  Fact 0.22: Venice's saint day is 25 April.
  Fact 0.23: Venice has an official website.
Sentence 1: Venice (/ ˈvɛnɪs /, VEN - iss; Italian: Venezia (veˈnɛttsja) (listen); Venetian: Venesia, Venexia (veˈnɛsja)) is a city in northeastern Italy and the capital of the Veneto region. It is situated across a group of 118 small islands that are separated by canals and linked by 400 bridges. The islands are located in the shallow Venetian Lagoon, an enclosed bay that lies between the mouths of the Po and the Piave rivers (more exactly between the Brenta and the Sile). Parts of Venice are renowned for the beauty of their settings, their architecture, and artwork. The lagoon and a part of the city are listed as a UNESCO World Heritage Site.
  Fact 1.0: Venice is a city in northeastern Italy.
  Fact 1.1: Venice is the capital of the Veneto region.
  Fact 1.2: Venice's Italian name is Venezia.
  Fact 1.3: Venice's Venetian names are Venesia and Venexia.
  Fact 1.4: Venice is situated across a group of 118 small islands.
  Fact 1.5: The islands of Venice are separated by canals.
  Fact 1.6: The islands of Venice are linked by 400 bridges.
  Fact 1.7: The islands are located in the shallow Venetian Lagoon.
  Fact 1.8: The Venetian Lagoon is an enclosed bay.
  Fact 1.9: The Venetian Lagoon lies between the mouths of the Po and the Piave rivers.
  Fact 1.10: More exactly, the Venetian Lagoon lies between the Brenta and the Sile.
  Fact 1.11: Parts of Venice are renowned for the beauty of their settings.
  Fact 1.12: Parts of Venice are renowned for their architecture.
  Fact 1.13: Parts of Venice are renowned for their artwork.
  Fact 1.14: The Venetian lagoon is listed as a UNESCO World Heritage Site.
  Fact 1.15: A part of the city of Venice is listed as a UNESCO World Heritage Site.

Retrieved items:
<item 1>
Mexico City
The city grew as the population did, coming up against the lake's waters. As the depth of the lake water fluctuated, Mexico City was subject to periodic
flooding. A major labor draft, the desagüe, compelled thousands of Indians over the colonial period to work on infrastructure to prevent flooding. Floods were
not only an inconvenience but also a health hazard, since during flood periods human waste polluted the city's streets. By draining the area, the mosquito
population dropped as did the frequency of the diseases they spread. However, draining the wetlands also changed the habitat for fish and birds and the areas
accessible for Indian cultivation close to the capital.
</item 1>

<item 2>
Trevi Fountain
The Trevi Fountain () is a fountain in the Trevi district in Rome, Italy, designed by Italian architect Nicola Salvi and completed by Giuseppe Pannini and
several others. Standing high and wide, it is the largest Baroque fountain in the city and the most famous fountain in the world. The fountain has appeared in
several notable films, including "Roman Holiday", Federico Fellini's "La Dolce Vita", the eponymous "Three Coins in the Fountain", "The Lizzie McGuire Movie",
and "Sabrina Goes to Rome".
</item 2>

<item 3>
Venice
Venice (/ ˈvɛnɪs /, VEN - iss; Italian: Venezia (veˈnɛttsja) (listen); Venetian: Venesia, Venexia (veˈnɛsja)) is a city in northeastern Italy and the capital of
the Veneto region. It is situated across a group of 118 small islands that are separated by canals and linked by 400 bridges. The islands are located in the
shallow Venetian Lagoon, an enclosed bay that lies between the mouths of the Po and the Piave rivers (more exactly between the Brenta and the Sile). Parts of
Venice are renowned for the beauty of their settings, their architecture, and artwork. The lagoon and a part of the city are listed as a UNESCO World Heritage
Site.
</item 3>

<item 4>
Venice
Venice Italian: Venezia Comune Comune di Venezia A collage of Venice: at the top left is the Piazza San Marco, followed by a view of the city, then the Grand
Canal, and (smaller) the interior of La Fenice and, finally, the Island of San Giorgio Maggiore. Flag Venice Location of Venice in Veneto Venice Venice (Italy)
Venice Venice (Europe) Show map of Veneto Show map of Italy Show map of Europe Show all Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N
12.33583 ° E ﻿ / 45.43750; 12.33583 Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N 12.33583 ° E ﻿ / 45.43750; 12.33583 Country Italy Region
Veneto Metropolitan city Venice (VE) Frazioni Chirignago, Favaro Veneto, Mestre, Marghera, Murano, Burano, Giudecca,
</item 4>

<item 5>
Mortara, Lombardy
Mortara is a town and "comune" in the region of Lombardy, Italy. It lies between the Agogna and Terdoppio rivers, in the historical district known as Lomellina,
a rice-growing agricultural center. It received the honorary title of city with a royal decree in 1706.
</item 5>

<item 6>
History of Rome
At the peak of Roman imperial power in the 2nd century, the population of the city numbered about a million people, a size that it never attained again until
its becoming the capital of the Republic of Italy in 1946; close to three percent of the population of the empire lived within its limits. Following the Crisis
of the Third Century and the transfer of the imperial capital to Constantinople in AD 330, Rome entered a period of gradual decline.
</item 6>

<item 7>
Squinzano
Squinzano (Salentino: ) is a town and "comune" in the province of Lecce in the Apulia region of south-east Italy. It is the twelfth-most populous city in the
province of Lecce.
</item 7>

<item 8>
Melbourne
After a trend of declining population density since World War II, the city has seen increased density in the inner and western suburbs, aided in part by
Victorian Government planning, such as Postcode 3000 and Melbourne 2030 which have aimed to curtail urban sprawl. According to the Australian Bureau of
Statistics as of June 2013, inner city Melbourne had the highest population density with 12,400 people per km2. Surrounding inner city suburbs experienced an
increase in population density between 2012 and 2013; Carlton (9,000 people per km2) and Fitzroy (7,900).
</item 8>

<item 9>
Population density
Cities with high population densities are, by some, considered to be overpopulated, though this will depend on factors like quality of housing and
infrastructure and access to resources. Most of the most densely populated cities are in Southeast Asia, though Cairo and Lagos in Africa also fall into this
category.
</item 9>

<item 10>
Venice
Mestre, Marghera, Murano, Burano, Giudecca, Lido, Zelarino Government Mayor Luigi Brugnaro (independent) Area Total 414.57 km (160.07 sq mi) Elevation 1 m (3
ft) Population (2018) Total 260,897 Density 630 / km (1,600 / sq mi) Demonym (s) (it) Veneziano, pl. Veneziani (en) Venetian, pl. Venetians Time zone UTC + 1
(CET) Summer (DST) UTC + 2 (CEST) Postal code 30100 Dialing code 041 ISTAT code 027042 Patron saint St. Mark the Evangelist Saint day 25 April Website Official
website
</item 10>
=== END ITEM id=de44566faac1a682 ===
