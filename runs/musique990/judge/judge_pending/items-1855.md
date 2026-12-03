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

=== ITEM id=e6d01c845a791946 ===
Gold sentences and facts:
Sentence 0: Cape Verde ( (listen)) or Cabo Verde ( (listen), ) (Portuguese: Cabo Verde, pronounced [ˈkabu ˈveɾdɨ]), officially the Republic of Cabo Verde, is an island country spanning an archipelago of 10 volcanic islands in the central Atlantic Ocean. It forms part of the Macaronesia ecoregion, along with the Azores, Canary Islands, Madeira, and the Savage Isles. In ancient times these islands were referred to as "the Islands of the Blessed" or the "Fortunate Isles". Located 570 kilometres (350 mi) west of the Cape Verde Peninsula off the coast of Northwest Africa, the islands cover a combined area of slightly over 4,000 square kilometres (1,500 sq mi).
  Fact 0.0: Cape Verde is also called Cabo Verde.
  Fact 0.1: Cape Verde's official name is the Republic of Cabo Verde.
  Fact 0.2: Cape Verde is an island country spanning an archipelago of 10 volcanic islands in the central Atlantic Ocean.
  Fact 0.3: Cape Verde forms part of the Macaronesia ecoregion, along with the Azores, Canary Islands, Madeira, and the Savage Isles.
  Fact 0.4: In ancient times the Cape Verde islands were referred to as "the Islands of the Blessed" or the "Fortunate Isles".
  Fact 0.5: Cape Verde is located 570 kilometres (350 mi) west of the Cape Verde Peninsula, off the coast of Northwest Africa.
  Fact 0.6: The Cape Verde islands cover a combined area of slightly over 4,000 square kilometres (1,500 sq mi).
Sentence 1: Amílcar Cabral International Airport , also known as Sal International Airport, is the main international airport of Cabo Verde. The airport is named after the revolutionary leader Amílcar Cabral. It is located two km west-southwest from Espargos on Sal Island. Sal was the main hub for the national airline, TACV; now it serves as a base for carrier Cabo Verde Express. This airport was also one of NASA's locations for a facility to handle the Space Shuttle after reentering from orbit.
  Fact 1.0: Amílcar Cabral International Airport is also known as Sal International Airport.
  Fact 1.1: Amílcar Cabral International Airport is the main international airport of Cabo Verde.
  Fact 1.2: Amílcar Cabral International Airport is named after the revolutionary leader Amílcar Cabral.
  Fact 1.3: Amílcar Cabral International Airport is located two km west-southwest from Espargos on Sal Island.
  Fact 1.4: Sal was the main hub for the national airline, TACV.
  Fact 1.5: Sal now serves as a base for carrier Cabo Verde Express.
  Fact 1.6: Amílcar Cabral International Airport was one of NASA's locations for a facility to handle the Space Shuttle after reentering from orbit.

Retrieved items:
<item 1>
Diana Bar
Diana Bar is a beach library and gallery in Póvoa de Varzim, Portugal. Before being a public library it was a historic café with the same name. It is located in
the south end of the city's main waterfront avenue, the Banhos Avenue ("Avenida dos Banhos", literally Baths Avenue).
</item 1>

<item 2>
Battle of Ponta Delgada
The naval Battle of Ponta Delgada, "Battle of São Miguel" or specifically the "Battle of Vila Franca do Campo" took place on 26 July 1582, off the coast of the
island of São Miguel in the Portuguese archipelago of the Azores, during the War of the Portuguese Succession. A combined corsair expedition, mainly French (an
Anglo-French fleet with Portuguese forces included), sailed against a Spanish naval force made up of Portuguese and Castilian ships, to preserve control of the
Azores under pretender António, Prior of Crato and to defend the islands from incorporation into the Iberian Union—the largest French force sent overseas before
the age of Louis XIV.
</item 2>

<item 3>
East Timor
Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto:
Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:``
Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34
° S 125.34 ° E ﻿ / - 8.34; 125.
</item 3>

<item 4>
Tejo Power Station (history)
The location chosen for this new building was plotted where the original Tejo Power Station still stood. Despite being made up of a combination of workshops and
warehouses, before demolishing it, a new location had to be found to accommodate these roles that were complementary but indispensable to the plant's operation.
Thus the decision was made to purchase the property and buildings where the old sugar refinery Senna Sugar Estates, Ltd. (owned by the "Companhia de Açúcar de
Moçambique" - Mozambique Sugar Company¬) used to lie, located on the power station's east side.
</item 4>

<item 5>
ISO 3166-2:BR
ISO 3166-2:BR is the entry for Brazil in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g. provinces or states) of all countries coded in ISO 3166-1.
</item 5>

<item 6>
Central do Brasil
Central do Brasil () is a major train station in the Brazilian city of Rio de Janeiro. It is the last stop of Rio's railway network, as well as a hub for
connection with the city subway and a bus station. Central do Brasil was also a preeminent stop in the interstate Central do Brasil railroad, which did link Rio
de Janeiro with São Paulo and Minas Gerais, though the railroad is now deactivated. The station is located in downtown Rio de Janeiro, along the Avenida
Presidente Vargas and across from the Campo de Santana park.
</item 6>

<item 7>
List of airports in Nigeria
Nigeria has 30 airports and 26 of the airports are operated by the Federal Airports Authority of Nigeria (FAAN), five of which are functional international
airports. It also has a state owned airport located in Akwa Ibom State. In addition, there are airstrips or airfields scattered around the country, built mainly
by the Nigerian Air Force and multinational oil companies.
</item 7>

<item 8>
Melbourne
Melbourne has four airports. Melbourne Airport, at Tullamarine, is the city's main international and domestic gateway and second busiest in Australia. The
airport is home base for passenger airlines Jetstar Airways and Tiger Airways Australia and cargo airlines Australian air Express and Toll Priority; and is a
major hub for Qantas and Virgin Australia. Avalon Airport, located between Melbourne and Geelong, is a secondary hub of Jetstar. It is also used as a freight
and maintenance facility. Buses and taxis are the only forms of public transport to and from the city's main airports. Air Ambulance facilities are available
for domestic and international transportation of patients. Melbourne also has a significant general aviation airport, Moorabbin Airport in the city's south east
that also handles a small number of passenger flights. Essendon Airport, which was once the city's main airport also handles passenger flights, general aviation
and some cargo flights.
</item 8>

<item 9>
Lumaco
Lumaco is a town and commune in Malleco Province in the Araucanía Region of Chile. Its name in Mapudungun means "water of "luma"". Lumaco is located to
northeast of Temuco and from Angol. It shares a boundary to the north with the communes of Purén and Los Sauces, to the east with Traiguén and Galvarino, to the
south with Cholchol and Carahue in Cautin Province, and the west with Tirúa and Contulmo in the Arauco Province of the Biobío Region.
</item 9>

<item 10>
Guinea-Bissau
On the evening of 12 April 2012, members of the country's military staged a coup d'état and arrested the interim president and a leading presidential candidate.
Former vice chief of staff, General Mamadu Ture Kuruma, assumed control of the country in the transitional period and started negotiations with opposition
parties.
</item 10>

<item 11>
Campestre do Menino Deus
Campestre do Menino Deus ("Campestral of Child God") is a bairro in the District of Sede in the municipality of Santa Maria, in the Brazilian state of Rio
Grande do Sul. It is located in north Santa Maria.
</item 11>

<item 12>
Rodovia dos Imigrantes
Rodovia dos Imigrantes (official designation SP‑160) is a highway in the state of São Paulo, Brazil. The highway connects the city of São Paulo to the Atlantic
coast and with the seaside cities of São Vicente and Praia Grande. It follows the route of Rodovia Anchieta and is also one of Brazil's busiest highways,
especially on weekends.
</item 12>

<item 13>
Ammerud
Ammerud is a part of Grorud Borough in Oslo, Norway known for its large Le Corbusier style housing blocks. The borough administration is located here.
</item 13>

<item 14>
José Antunes Sobrinho
In the original city plan, the interstate buses should also stop at the Central Station. Because of the growth of Brasília (and corresponding growth in the bus
fleet), today the interstate buses leave from the older interstate station (called Rodoferroviária), located at the western end of the Eixo Monumental. The
Central Bus Station also contains a main metro station. A new bus station was opened in July 2010. It is on Saída Sul (South Exit) near Parkshopping Mall and
with its metro station, and it's also an inter-state bus station, used only to leave the Federal District.
</item 14>

<item 15>
Amílcar Cabral International Airport
Amílcar Cabral International Airport , also known as Sal International Airport, is the main international airport of Cabo Verde. The airport is named after the
revolutionary leader Amílcar Cabral. It is located two km west-southwest from Espargos on Sal Island. Sal was the main hub for the national airline, TACV; now
it serves as a base for carrier Cabo Verde Express. This airport was also one of NASA's locations for a facility to handle the Space Shuttle after reentering
from orbit.
</item 15>

<item 16>
Greater Metropolitan Area of Minho
Greater Metropolitan Area of Minho () is a former administrative division in Portugal. Founded in 2004, it consisted of 12 municipalities in the north of the
country: Amares, Barcelos, Braga, Cabeceiras de Basto, Fafe, Guimarães, Póvoa de Lanhoso, Terras de Bouro, Vieira do Minho, Vila Nova de Famalicão, Vila Verde
and Vizela, all of them part of the former Braga District. It was disbanded in 2009, when the intermunicipal communities Ave and Cávado were formed.
</item 16>

<item 17>
Kempegowda International Airport
Kempegowda International Airport (IATA: BLR, ICAO: VOBL) is an international airport serving Bangalore, the capital of the Indian state of Karnataka. Spread
over 4,000 acres (1,600 ha), it is located about 40 kilometres (25 mi) north of the city near the village of Devanahalli. It is owned and operated by Bangalore
International Airport Limited (BIAL), a public -- private consortium. The airport opened in May 2008 as an alternative to increased congestion at HAL Airport,
the original primary commercial airport serving the city. It is named after Kempe Gowda I, the founder of Bangalore. Kempegowda International Airport became
Karnataka's first fully solar powered airport developed by CleanMax Solar.
</item 17>

<item 18>
Marshall Islands International Airport
Marshall Islands International Airport , also known as Amata Kabua International Airport, is located in the western part of Rairok on the south side of Majuro
Atoll, the capital of the Republic of the Marshall Islands. The airport was built during World War II (1943) on Anenelibw and Lokojbar islets. It replaced
Majuro Airfield, a coral-surfaced airstrip at Delap Island near the eastern end of Majuro Atoll that had been originally constructed by Japanese occupation
forces in 1942.
</item 18>

<item 19>
José Antunes Sobrinho
The city has a unique status in Brazil, as it is an administrative division rather than a legal municipality like other cities in Brazil. The name 'Brasília' is
commonly used as a synonym for the Federal District through synecdoche; However, the Federal District is composed of 31 administrative regions, only one of
which is Brasília proper, with a population of 209,926 in a 2011 survey; Demographic publications generally do not make this distinction and list the population
of Brasília as synonymous with the population of the Federal District, considering the whole of it as its metropolitan area. The city was one of the main host
cities of the 2014 FIFA World Cup. Additionally, Brasília hosted the 2013 FIFA Confederations Cup.
</item 19>

<item 20>
Caribbean and Central America Action
Caribbean and Central American Action is a 501(c)3 non-profit organization which has hosted the annual Miami Conference on the Caribbean & Central America for
the past 33 years.
</item 20>

<item 21>
Tambao
Tambao is a Manganese deposit and potential mine site in the Oudalan Province, located in the Sahel Region, which the far northeastern part of Burkina Faso.
Tambao has been estimated, when exploited, to be one of the largest deposits in the region. Its development, a major priority of the Burkinabe state, has been
an on and off project since the 1990s. Barely served by roads or other infrastructure, the Tambao reserves are some north of Kaya and northeast of the capital,
namely Ouagadougou. The Tambao Airport has been recently built to serve the deposit and the corresponding villages.
</item 21>

<item 22>
Hong Kong International Airport
Hong Kong International Airport (IATA: HKG, ICAO: VHHH) is the main airport in Hong Kong. It is located on the island of Chek Lap Kok, which largely comprises
land reclaimed for the construction of the airport itself. The airport is also colloquially known as Chek Lap Kok Airport (赤鱲角機場), to distinguish it from its
predecessor, the closed Kai Tak Airport.
</item 22>

<item 23>
Camaipi River do Vila Nova River
Camaipi River is a river of Amapá state in Brazil. It is a tributary of the Vila Nova River which in turn is part of the Amazon River system.
</item 23>

<item 24>
Freeflight International Airport
Freeflight International Airport, also known as Dyess Army Airfield, is a military airbase at Roi-Namur on Kwajalein Atoll, Marshall Islands. It is owned by the
United States Army. This airport is assigned the location identifier ROI by the FAA, but has received no designation by the IATA.
</item 24>

<item 25>
Milingimbi Airport
Milingimbi Airport is an airport located east northeast of Milingimbi on Milingimbi Island, Northern Territory in Australia. The airport received funding for
security upgrades in 2006.
</item 25>

<item 26>
Estanislau da Silva
After Timor Leste achieved independence in 2002, Da Silva was appointed as the country's first Minister for Agriculture, Forestry and Fisheries. On 10 July
2006, he was sworn in as the First Deputy Prime Minister of Timor Leste. He was sworn in as the acting Prime Minister on 19 May 2007 to replace José Ramos-Horta
who had been elected President of the young nation. He left office when Xanana Gusmão was sworn in as Prime Minister on 8 August 2007, following the June 2007
parliamentary election.
</item 26>

<item 27>
Pedro Álvares Cabral
Pedro Álvares Cabral (European Portuguese: (ˈpeðɾu ˈaɫvɐr (ɨ) ʃ kɐˈβɾaɫ) or Brazilian Portuguese: (ˈpedɾu ˈawvaɾis kaˈbɾaw); c. 1467 or 1468 -- c. 1520) was a
Portuguese nobleman, military commander, navigator and explorer regarded as the European discoverer of Brazil. In 1500 Cabral conducted the first substantial
exploration of the northeast coast of South America and claimed it for Portugal. While details of Cabral's early life remain unclear, it is known that he came
from a minor noble family and received a good education. He was appointed to head an expedition to India in 1500, following Vasco da Gama's newly - opened route
around Africa. The undertaking had the aim of returning with valuable spices and of establishing trade relations in India -- bypassing the monopoly on the spice
trade then in the hands of Arab, Turkish and Italian merchants.
</item 27>

<item 28>
Modelo Brewery
Modelo Brewery designed by the Cuban architect, Enrique Luis Varela, was built in 1948 for Compañia Ron Bacardi S.A.. Its address is Corner of Carretera Central
(at the corner of 52), Cotorro, Havana, Cuba. This industrial building marries the monumental proportions that are typical of Varela's works (such as Revolution
Square in Havana), with the energy of flow of a modern approach. The corner is smartly resolved as a cylinder that becomes a hinge between the two facades. One
side is dotted with small, reiterated windows and the other almost blank, marked by horizontal bands reminiscent of streamlined architecture.
</item 28>

<item 29>
Beberibe River
Beberibe River is a river located in Pernambuco, Brazil. The river rises in the city of Camaragibe from the confluence of the rivers Araçá and Pacas, and is
23.7 km long. Its drainage basin measures 81 square kilometers and includes the following cities: Recife ( 65% ), Olinda ( 21% ) and Camaragibe ( 14% ). Today,
the main tributaries are the Euclides channel, Malaria channel and Vasco da Gama channel all located in Recife metropolitan area. The Beberibe meets the
Capibaribe River near to the end of Aurora street (Recife city center) to flow into the Atlantic Ocean. The name Beberibe means "where the sugar cane grows".
</item 29>

<item 30>
East Timor
34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli
Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese
Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National
Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October
1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 /
sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,
</item 30>

<item 31>
Cape Verde
Cape Verde ( (listen)) or Cabo Verde ( (listen), ) (Portuguese: Cabo Verde, pronounced [ˈkabu ˈveɾdɨ]), officially the Republic of Cabo Verde, is an island
country spanning an archipelago of 10 volcanic islands in the central Atlantic Ocean. It forms part of the Macaronesia ecoregion, along with the Azores, Canary
Islands, Madeira, and the Savage Isles. In ancient times these islands were referred to as "the Islands of the Blessed" or the "Fortunate Isles". Located 570
kilometres (350 mi) west of the Cape Verde Peninsula off the coast of Northwest Africa, the islands cover a combined area of slightly over 4,000 square
kilometres (1,500 sq mi).
</item 31>

<item 32>
Pedro Álvares Cabral
His fleet of 13 ships sailed far into the western Atlantic Ocean, perhaps intentionally, where he made landfall on what he initially assumed to be a large
island. As the new land was within the Portuguese sphere according to the Treaty of Tordesillas, Cabral claimed it for the Portuguese Crown. He explored the
coast, realizing that the large land mass was probably a continent, and dispatched a ship to notify King Manuel I of the new territory. The continent was South
America, and the land he had claimed for Portugal later came to be known as Brazil. The fleet reprovisioned and then turned eastward to resume the journey to
India.
</item 32>

<item 33>
José Pinto Coelho
José de Almeida e Vasconcelos Pinto Coelho (born Lisbon, Campo Grande, 27 September 1960) commonly known just by José Pinto-Coelho, is a Portuguese far-right
and nationalist politician, president of the National Renovator Party (Partido Nacional Renovador) since 2005.
</item 33>

<item 34>
Guinea-Bissau
Beginning around 2005, drug traffickers based in Latin America began to use Guinea-Bissau, along with several neighboring West African nations, as a
transshipment point to Europe for cocaine. The nation was described by a United Nations official as being at risk for becoming a "narco-state". The government
and the military have done little to stop drug trafficking, which increased after the 2012 coup d'état.
</item 34>

<item 35>
Boeing South Carolina
Boeing South Carolina (previously Boeing Charleston) is an assembly site for Boeing's Commercial Airplanes division, located in North Charleston, South
Carolina. The site is the major manufacturing, assembly and delivery site for Boeing commercial aircraft in the eastern United States and is one of the largest
employment centers in the state. The site currently serves as one of two final assembly and delivery points for the Boeing 787 Dreamliner. The site has seen
rapid investment and growth since Boeing made a number of purchases in 2008 and 2009 from its former suppliers Vought and Global Aeronautica who had factories
there. The Boeing South Carolina Delivery Center, a 57,920 - square - foot (5,381 m) facility, opened on Nov. 12, 2011, and delivers South Carolina - built 787s
to customers from around the world. As of September 28, 2017 the site employs 6,943 workers and contractors
</item 35>

<item 36>
Calicut International Airport
Calicut International Airport , also known as Karipur Airport, is an international airport serving the cities of Kozhikode and Malappuram in Kerala, India. The
airport opened on 13 April 1988. It is located in Karipur, about from Kozhikode and from Malappuram. The airport serves as an operating base for Air India
Express. It was the twelfth-busiest airport in India in terms of overall passenger traffic. It is the third-busiest airport in Kerala after Kochi and
Thiruvananthapuram. It was given international airport status on 2 February 2006.
</item 36>

<item 37>
Black people
Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of
Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black
majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected
the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its
first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
</item 37>

<item 38>
Boston
Logan Airport, located in East Boston and operated by the Massachusetts Port Authority (Massport), is Boston's principal airport. Nearby general aviation
airports are Beverly Municipal Airport to the north, Hanscom Field to the west, and Norwood Memorial Airport to the south. Massport also operates several major
facilities within the Port of Boston, including a cruise ship terminal and facilities to handle bulk and container cargo in South Boston, and other facilities
in Charlestown and East Boston.
</item 38>

<item 39>
Redenção, Ceará
Redenção is a municipality in the state of Ceará, in the Northeast region of Brazil. located 55 km away from Fortaleza, the capital of the state. Redenção in
Portuguese means redemption, and the city has this name because it was the first city in Brazil that abolished its slaves.
</item 39>

<item 40>
Santiago de Cassurrães e Póvoa de Cervães
Santiago de Cassurrães e Póvoa de Cervães is a civil parish in the municipality of Mangualde, Portugal. It was formed in 2013 by the merger of the former
parishes Santiago de Cassurrães and Póvoa de Cervães. The population in 2011 was 1,414, in an area of 30.03 km².
</item 40>

<item 41>
LaBelle Municipal Airport
LaBelle Municipal Airport is a public-use airport located south of the central business district of the city of LaBelle in Hendry County, Florida, United
States. The airport is publicly owned.
</item 41>

<item 42>
Black people
From the years 1500 to 1850, an estimated 3.5 million captives were forcibly shipped from West/Central Africa to Brazil; the territory received the highest
number of slaves of any country in the Americas. Scholars estimate that more than half of the Brazilian population is at least in part descended from these
individuals. Brazil has the largest population of Afro-descendants outside of Africa. In contrast to the US, during the slavery period and after, the Portuguese
colonial government and later Brazilian government did not pass formal anti-miscegenation or segregation laws. As in other Latin countries, intermarriage was
prevalent during the colonial period and continued afterward. In addition, people of mixed race (pardo) often tended to marry white, and their descendants
became accepted as white. As a result, some of the European descended population also has West African or Amerindian blood. According to the last census of the
20th century, in which Brazilians could choose from five color/ethnic categories with which they identified, 54% of individuals identified as white, 6.2%
identified as black, and 39.5% identified as pardo (brown) — a broad multi-racial category, including tri-racial persons.
</item 42>

<item 43>
Charlotte Douglas International Airport
Charlotte Douglas International Airport (IATA: CLT, ICAO: KCLT, FAA LID: CLT) is a joint civil - military public international airport located in Charlotte,
North Carolina, United States. Established in 1935 as Charlotte Municipal Airport, in 1954 the airport was renamed Douglas Municipal Airport after former
Charlotte mayor Ben Elbert Douglas Sr., who had overseen the airport's construction. The airport gained its current name in 1982 and, as of September 2017, it
is the second largest hub for American Airlines after Dallas / Fort Worth International Airport, with service to 161 domestic and international destinations. As
of 2016 it was the 11th busiest airport in the United States, ranked by passenger traffic and 6th by aircraft movements. It was also the 7th busiest airport in
the world ranked by aircraft movements However, Charlotte is the largest airport in the United States without any nonstop service to Asia, and it only ranks
19th by international passenger traffic. The airport serves as a major gateway to the Caribbean Islands. CLT covers 5,558 acres (2,249 ha) of land.
</item 43>

<item 44>
Guinea-Bissau
Portuguese natives comprise a very small percentage of Guinea-Bissauans. After Guinea-Bissau gained independence, most of the Portuguese nationals left the
country. The country has a tiny Chinese population. These include traders and merchants of mixed Portuguese and Chinese ancestry from Macau, a former Asian
Portuguese colony.
</item 44>

<item 45>
Dallas/Fort Worth International Airport
Dallas/Fort Worth International Airport (IATA: DFW, ICAO: KDFW, FAA LID: DFW) is the primary international airport serving the Dallas–Fort Worth metroplex area
in the U.S. state of Texas.
</item 45>

<item 46>
Corfu International Airport
Corfu International Airport "Ioannis Kapodistrias" () or Ioannis Kapodistrias (Capodistrias) International Airport is a government-owned airport on the Greek
island of Corfu at Kerkyra, serving both scheduled and charter flights from European cities. Air traffic peaks during the summer season, between April and
October.
</item 46>

<item 47>
Pedro Álvares Cabral
Although the previous expedition of Vasco da Gama to India, on its sea route, had recorded signs of land west of the southern Atlantic Ocean (in 1497), Cabral
is regarded as the first captain who ever touched four continents, leading the first expedition that united Europe, Africa, America, and Asia.
</item 47>

<item 48>
Amaimo
Amaimo is an autonomous rural town located in Imo State, southeastern Nigeria. It is located near the city of Owerri. Amaimo is located in the North East of
Ikeduru Local Government Area. It is bounded on the North by Ehime in Mbano LGA, on the South and East by Ugiri-Ike and Ahiazu in Mbaise; on the North-West by
Inyishi and Eziama in Ikeduru LGA and on the South-West by Amakaohia Ikeduru.
</item 48>

<item 49>
Armando Zeferino Soares
Armando Zeferino Soares, (1920 in São Nicolau, Cape Verde - April 3, 2007) was a Capeverdean composer, author of the famous song "Sodade".
</item 49>

<item 50>
UDRA
UDRA (União Desportiva Rei Amador) is a football club that plays in the São Tomé and Príncipe Championship. The team is based in the southern part of the island
of São Tomé in the city of São João dos Angolares and plays at Campo de Ribeira Peixe nearby. The club is named after Rei Amador, a slave king in Angolares
mythology.
</item 50>

<item 51>
Guinea-Bissau
Only 14% of the population speaks Portuguese, established as the official language in the colonial period. Almost half the population (44%) speaks Crioulo, a
Portuguese-based creole language, and the remainder speak a variety of native African languages. The main religions are African traditional religions and Islam;
there is a Christian (mostly Roman Catholic) minority. The country's per-capita gross domestic product is one of the lowest in the world.
</item 51>

<item 52>
A Coruña Airport
A Coruña Airport , formerly known as Alvedro Airport, is the airport serving the Galician city of A Coruña in northwestern Spain. The airport is located in the
municipality of Culleredo, approximately from the city center. It is a part of the network of airports managed by Aena, a Spanish state-owned company
responsible for airport management. Air traffic control is provided by Ferronats. In 2014, 988,834 passengers used the airport.
</item 52>

<item 53>
National Telecommunications Agency (Brazil)
The National Telecommunications Agency () or Anatel is a special agency in Brazil created by the general telecommunications act (Law 9472, 16/07/1997) in 1997
and governed by Decree 2338 of 07/10/1997. The agency is administratively and financially independent, and not hierarchically subordinate to any government
agency. Its decisions can only be appealed in court. From the Ministry of Communications, Anatel has inherited the powers of granting, regulating and
supervising telecommunications in Brazil as well as much technical expertise and other material assets.
</item 53>

<item 54>
Piaçaca River
Piaçaca River is a river of Amapá state in Brazil. It is a tributary of the Vila Nova River which in turn is part of the Amazon River basin.
</item 54>

<item 55>
Carreño
Carreño is a municipality in the autonomous community of the Principality of Asturias, Spain. It is bordered by Corvera de Asturias on the west, Gozón on the
north, the Cantabrian Sea on the north and east, and Gijón on the east and south. Its capital is Candás.
</item 55>

<item 56>
São José dos Campos
São José dos Campos (, meaning Saint Joseph of the Fields) is a major city and the seat of the municipality of the same name in the state of São Paulo, Brazil.
One of the leading industrial and research centers with emphasis in aerospace sciences in Latin America, the city is located in the Paraíba Valley, between the
two most active production and consumption regions in the country, São Paulo ( from the city) and Rio de Janeiro (). It is the main city of the Metropolitan
Region of Vale do Paraíba e Litoral Norte. A native of São José dos Campos is called a "joseense" ().
</item 56>

<item 57>
Franklin County Regional Airport
Franklin County Regional Airport , formerly known as Chambersburg Municipal Airport, is a general aviation airport located three miles (5 km) north of the
Borough of Chambersburg, in Franklin County, Pennsylvania, USA. The airport is situated approximately 45 miles southwest of Harrisburg.
</item 57>

<item 58>
John Wayne Airport
All three terminals, A, B and C, are within the same Thomas F. Riley building and security screened passengers can move "airside" between all terminal areas.
Security screening lanes exist in all three terminals adjacent to check in. All security screening areas also have a "fast track" lane for first class and elite
frequent fliers along with full TSA Pre Check availability based on TSA defined schedules. Switching between terminals indoors before security "landside" is
also possible, the check in counter areas between all three terminals have connecting walkways to allow access between all terminals. Complimentary Wi-Fi is
provided in all three terminals.
</item 58>

<item 59>
Portuguese Empire
Although the royal family returned to Portugal in 1821, the interlude led to a growing desire for independence amongst Brazilians. In 1822, the son of Dom João
VI, then prince - regent Dom Pedro I, proclaimed the independence of Brazil on September 7, 1822, and was crowned Emperor of the new Empire of Brazil. Unlike
the Spanish colonies of South America, Brazil's independence was achieved without significant bloodshed.
</item 59>

<item 60>
Jacques Huber
Jacques Huber (13 October 1867 Schleitheim – 18 February 1914 Belém) was a Swiss-Brazilian botanist who did pioneering work on the flora of the Amazon from 1895
until his death. He created and organized the herbarium and arboretum in Belém, Brazil, and was director of the Museu Paraense Emílio Goeldi from 1907 until he
died.
</item 60>

<item 61>
Morrumbene District
Morrumbene District is a district of Inhambane Province in south-east Mozambique. Its principal town is Morrumbene. The district is located at the east of the
province and borders with Massinga District in the north, Homoine District in the south, and with Funhalouro District in the west. In the east, the district is
bounded by the Indian Ocean. The area of the district is . In terms of the area, this is the biggest district of Inhambane Province. It has a population of
124,471 .
</item 61>

<item 62>
Halifax International Airport Authority
The Halifax International Airport Authority (HIAA) is a Canadian airport authority charged with operating Halifax Stanfield International Airport on behalf of
Transport Canada.
</item 62>

<item 63>
Alvarado Transportation Center
The Alvarado Transportation Center (ATC) is a multimodal transit hub located at 100 1st Street SW in Downtown Albuquerque, New Mexico. The complex was built as
a hub for Albuquerque's regional transit system and as a replacement for Albuquerque's previous bus depot and train station. The center serves ABQ RIDE, Amtrak,
Greyhound Lines, and the New Mexico Rail Runner Express commuter rail line.
</item 63>

<item 64>
Lionel Medeiros
Lionel Jesus Gonçalves Medeiros (born 14 April 1977 in Orléans, France) is a Portuguese retired footballer who played as a central defender.
</item 64>

<item 65>
Brazilian Portuguese
In 1990, the Community of Portuguese Language Countries (CPLP), which included representatives from all countries with Portuguese as the official language,
reached an agreement on the reform of the Portuguese orthography to unify the two standards then in use by Brazil on one side and the remaining
Portuguese-speaking countries on the other. This spelling reform went into effect in Brazil on 1 January 2009. In Portugal, the reform was signed into law by
the President on 21 July 2008 allowing for a 6-year adaptation period, during which both orthographies co-existed. All of the CPLP countries have signed the
reform. In Brazil, this reform has been in force since January 2016. Portugal and other Portuguese-speaking countries have since begun using the new
orthography.
</item 65>

<item 66>
Estádio do Arruda
Estádio José do Rego Maciel, also known as Estádio do Arruda, is a multi-purpose stadium in Recife, Brazil. It is currently used mostly for football matches.
The stadium was built in 1972 and is able to hold 60,044 spectators. Estádio do Arruda is owned by Santa Cruz Futebol Clube. The stadium is named after José do
Rego Maciel, who was Recife's mayor between 1952 and 1955.
</item 66>

<item 67>
Guinea-Bissau
An armed rebellion beginning in 1956 by the African Party for the Independence of Guinea and Cape Verde (PAIGC) under the leadership of Amílcar Cabral gradually
consolidated its hold on then Portuguese Guinea. Unlike guerrilla movements in other Portuguese colonies, the PAIGC rapidly extended its military control over
large portions of the territory, aided by the jungle-like terrain, its easily reached borderlines with neighbouring allies, and large quantities of arms from
Cuba, China, the Soviet Union, and left-leaning African countries. Cuba also agreed to supply artillery experts, doctors, and technicians. The PAIGC even
managed to acquire a significant anti-aircraft capability in order to defend itself against aerial attack. By 1973, the PAIGC was in control of many parts of
Guinea, although the movement suffered a setback in January 1973 when Cabral was assassinated.
</item 67>

<item 68>
Afonso, Duke of Porto
Infante D. Afonso of Braganza, Duke of Porto (; 31 July 1865 in Palace of Ajuda, Lisbon – 21 February 1920 in Naples, Italy) was a Portuguese Infante of the
House of Braganza, the son of King Dom Luis I of Portugal and his wife, Dona Maria Pia of Savoy. From 1908 to the abolition of the Portuguese Monarchy in 1910
he was the Prince Royal of Portugal as heir presumptive to his nephew, King Dom Manuel II.
</item 68>

<item 69>
David Melgueiro
David Melgueiro (Porto, ? – Porto, 1673?) is supposed to have been a Portuguese navigator and explorer. He allegedly sailed across the Northeast Passage in 1660
by travelling from Japan to Portugal through the Arctic Ocean at a time when Portuguese vessels were banned from Japan.
</item 69>

<item 70>
Philadelphia
Two airports serve Philadelphia: the Philadelphia International Airport (PHL), straddling the southern boundary of the city, and the Northeast Philadelphia
Airport (PNE), a general aviation reliever airport in Northeast Philadelphia. Philadelphia International Airport provides scheduled domestic and international
air service, while Northeast Philadelphia Airport serves general and corporate aviation. In 2013, Philadelphia International Airport was the 15th busiest
airport in the world measured by traffic movements (i.e. takeoffs and landings). It is also the second largest hub and primary international hub for American
Airlines.
</item 70>

<item 71>
Dubai International Airport
Dubai International Airport has three terminals. Terminal 1 has one concourse (concourse D), Terminal 2 is set apart from the other two main buildings and
Terminal 3 is divided into Concourse A, B, and C. The cargo terminal is capable of handling 3 million tonnes of cargo annually and a general aviation terminal
(GAT) is close by.
</item 71>

<item 72>
Seoul
Incheon International Airport, opened in March 2001 in Yeongjong island, is now responsible for major international flights. Incheon International Airport is
Asia's eighth busiest airport in terms of passengers, the world's fourth busiest airport by cargo traffic, and the world's eighth busiest airport in terms of
international passengers in 2014. In 2016, 57,765,397 passengers used the airport.
</item 72>

<item 73>
Cochin International Airport
With over 2 million sq ft in area, the airport's Terminal 3 is India's fourth largest terminal. On 18 August 2015, Cochin International Airport became the
world's first fully solar powered airport with the inauguration of a dedicated solar plant.
</item 73>

<item 74>
Cando Municipal Airport
Cando Municipal Airport is a public airport located one mile (1.6 km) west of the central business district of Cando, North Dakota, in Towner County, North
Dakota, United States. It is owned by the Cando Airport Authority.
</item 74>

<item 75>
Canhotinho
Canhotinho ("Little Left-handed") is a city located in the state of Pernambuco, Brazil. Located at 223 km away from Recife, capital of the state of Pernambuco.
Has an estimated (Ibge 2009) population of 24.381 inhabitants.
</item 75>

<item 76>
ISO 3166-2:KM
ISO 3166-2:KM is the entry for the Comoros in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO),
which defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 76>

<item 77>
Houston
The second-largest commercial airport is William P. Hobby Airport (named Houston International Airport until 1967) which operates primarily short- to
medium-haul domestic flights. However, in 2015 Southwest Airlines launched service from a new international terminal at Hobby airport to several destinations in
Mexico, Central America, and the Caribbean. These were the first international flights flown from Hobby since 1969. Houston's aviation history is showcased in
the 1940 Air Terminal Museum located in the old terminal building on the west side of the airport. Hobby Airport has been recognized with two awards for being
one of the top five performing airports in the world and for customer service by Airports Council International.
</item 77>

<item 78>
Portugal
Portugal spearheaded European exploration of the world and the Age of Discovery. Prince Henry the Navigator, son of King João I, became the main sponsor and
patron of this endeavour. During this period, Portugal explored the Atlantic Ocean, discovering several Atlantic archipelagos like the Azores, Madeira, and Cape
Verde, explored the African coast, colonized selected areas of Africa, discovered an eastern route to India via the Cape of Good Hope, discovered Brazil,
explored the Indian Ocean, established trading routes throughout most of southern Asia, and sent the first direct European maritime trade and diplomatic
missions to China and Japan.
</item 78>

<item 79>
Tsili Tsili Airfield
Tsili Tsili (Tsile-Tsile) Airfield is a former World War II airfield in Morobe Province, Papua New Guinea. The airfield was abandoned after the war and today
has almost totally returned to its natural state.
</item 79>

<item 80>
Mohammed V International Airport
Mohammed V International Airport (; , ; Berber: ⴰⵣⴰⴳⵯⵣ ⴰⴳⵔⵖⵍⴰⵏ ⵎⵓⵃⵎⵎⴷ ⵡⵙ5; ) is an international airport serving Casablanca, Morocco. Located in Nouaceur
Province, it is operated by ONDA (). With just under 8 million passengers passing through the airport in 2014, it was the busiest airport in Morocco and the
fourth busiest in Africa. In August 2014, ONDA reported a year-on-year increase of 7.28% passenger traffic, to 918,238. The airport serves as hub for Royal Air
Maroc, Jetairfly, Air Arabia Maroc and RAM Express. It is named after King Mohammed V of Morocco.
</item 80>

<item 81>
Graz Airport
In early 21st century, the number of passengers exceeded the 750,000-mark and in 2004 was just below 900,000. This led to the final extension of the current
terminal building in 2003 and the construction of a second terminal in 2005.
</item 81>

<item 82>
Tupanatinga
Tupanatinga is a city located in the state of Pernambuco, Brazil. Located at 306 km away from Recife, capital of the state of Pernambuco. Has an estimated (Ibge
2009) population of 19.026 inhabitants.
</item 82>

<item 83>
Ofu Airport
Ofu Airport is a public airport located one mile (2 km) southeast of the village of Ofu on the island of Ofu in American Samoa, an unincorporated territory of
the United States. This airport is publicly owned by Government of American Samoa.
</item 83>

<item 84>
Montevideo
The State Railways Administration of Uruguay (AFE) operates three commuter rail lines, namely the Empalme Olmos, San Jose and Florida. These lines operate to
major suburban areas of Canelones, San José and Florida. Within the Montevideo city limits, local trains stop at Lorenzo Carnelli, Yatai (Step Mill), Sayago,
Columbus (line to San Jose and Florida), Peñarol and Manga (line Empalme Olmos) stations. The historic 19th century General Artigas Central Station located in
the neighbourhood of Aguada, six blocks from the central business district, was abandoned 1 March 2003 and remains closed. A new station, 500 metres (1,600 ft)
north of the old one and part of the Tower of Communications modern complex, has taken over the rail traffic.
</item 84>

<item 85>
East Timor
567 billion Per capita $5,479 (148th) GDP (nominal) 2014 estimate Total $2.498 billion Per capita $3,330 HDI (2015) 0.605 medium 133rd Currency United States
Dollar (USD) Time zone (UTC + 9) Drives on the left Calling code + 670 ISO 3166 code TL Internet TLD. tl Website timor-leste.gov.tl Fifteen further ``national
languages ''are recognised by the Constitution. Centavo coins also used.. tp has been phased out.
</item 85>

<item 86>
José Antunes Sobrinho
Brasília has also been the focus of modern-day literature. Published in 2008, The World In Grey: Dom Bosco's Prophecy, by author Ryan J. Lucero, tells an
apocalypticle story based on the famous prophecy from the late 19th century by the Italian saint Don Bosco. According to Don Bosco's prophecy: "Between
parallels 15 and 20, around a lake which shall be formed; A great civilization will thrive, and that will be the Promised Land." Brasília lies between the
parallels 15° S and 20° S, where an artificial lake (Paranoá Lake) was formed. Don Bosco is Brasília's patron saint.
</item 86>

<item 87>
Republic of the Congo
Transport in the Republic of the Congo includes land, air and water transportation. The country's rail system was built by forced laborers during the 1930s and
largely remains in operation. There are also over 1000 km of paved roads and two major international airports (Maya-Maya Airport and Pointe Noire Airport) which
have flights to Paris and many African cities. The country also has a large port on the Atlantic Ocean at Pointe-Noire and others along the Congo River at
Brazzaville and Impfondo.
</item 87>

<item 88>
Kuala Lumpur International Airport
Kuala Lumpur International Airport (KLIA) (Malay: Lapangan Terbang Antarabangsa Kuala Lumpur) (IATA: KUL, ICAO: WMKK) is Malaysia's main international airport
and one of the major airports in South East Asia. It is located in Sepang district of Selangor, approximately 45 kilometres (28 mi) south of Kuala Lumpur city
centre and serves the Greater Klang Valley conurbation.
</item 88>

<item 89>
Namibia
Namibia (i/nəˈmɪbiə/, /næˈ-/), officially the Republic of Namibia (German:  Republik Namibia (help·info); Afrikaans: Republiek van Namibië) is a country in
southern Africa whose western border is the Atlantic Ocean. It shares land borders with Zambia and Angola to the north, Botswana to the east and South Africa to
the south and east. Although it does not border Zimbabwe, a part of less than 200 metres of the Zambezi River (essentially a small bulge in Botswana to achieve
a Botswana/Zambia micro-border) separates it from that country. Namibia gained independence from South Africa on 21 March 1990, following the Namibian War of
Independence. Its capital and largest city is Windhoek, and it is a member state of the United Nations (UN), the Southern African Development Community (SADC),
the African Union (AU), and the Commonwealth of Nations.
</item 89>

<item 90>
Tinson Pen Aerodrome
Tinson Pen Aerodrome in Kingston, Jamaica is the largest of Jamaica's three domestic airports. It is located on Marcus Garvey Drive, a major highway that links
Kingston to the nearby residential community of Portmore. The airport is also located near the Kingston Free Zone, a transshipment port. The airport caters
mainly to business travellers. The airport also provides a vital commercial link between the cities of Kingston and Montego Bay.
</item 90>

<item 91>
Centro Social Deportivo Barber
Sport Voetbal Centro Social Deportivo Barber is a Curaçao football team located in WestPunt municipality Barber, and playing in the Curaçao League First
Division.
</item 91>

<item 92>
Portimão Airport
Portimão Airport is a small airport in "Montes de Alvor", near the city of Portimão in Algarve, Portugal. The airport has one single short asphalt runway in the
11/29 direction and is mainly used by general aviation, with parachuting being common from the airfield.
</item 92>

<item 93>
Portugal
This in turn led to the establishment of the right-wing dictatorship of the Estado Novo under António de Oliveira Salazar in 1933. Portugal was one of only five
European countries to remain neutral in World War II. From the 1940s to the 1960s, Portugal was a founding member of NATO, OECD and the European Free Trade
Association (EFTA). Gradually, new economic development projects and relocation of mainland Portuguese citizens into the overseas provinces in Africa were
initiated, with Angola and Mozambique, as the largest and richest overseas territories, being the main targets of those initiatives. These actions were used to
affirm Portugal's status as a transcontinental nation and not as a colonial empire.
</item 93>

<item 94>
Salamansa
Salamansa is a village in the northeastern part of the island of Sao Vicente, Cape Verde. It is situated on the north coast, approximately 5 km northeast of the
city centre of Mindelo. In 2010 its population was 1,179. Salamansa is a fishing village with a long sandy beach.
</item 94>

<item 95>
Tancredo Neves, Santa Maria
Tancredo Neves ("Tancredo Neves - Brazilian President") is a bairro in the District of Sede in the municipality of Santa Maria, in the Brazilian state of Rio
Grande do Sul. It is located in west Santa Maria.
</item 95>

<item 96>
Indira Gandhi International Airport
Terminal 1A was built in the late 1980s to cater to Indian Airlines. It had to be refurbished after a fire gutted the interiors and DIAL significantly upgraded
the terminal. It was used by Air India for its airbus operations until it shifted to the new Terminal 3 on 11 November 2010. The terminal is now closed and is
expected to be torn down on the completion of newer terminals.
</item 96>

<item 97>
SP-83
The SP-83 is a highway in the southeastern part of the state of São Paulo in Brazil. The highway is known as the Rodovia Anel Viário José Roberto Magalhães
Teixeira in its entire length.
</item 97>

<item 98>
ISO 3166-2:CV
ISO 3166-2:CV is the entry for Cabo Verde in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO),
which defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 98>

<item 99>
El Salvador
El Salvador lies in the isthmus of Central America between latitudes 13 ° and 15 ° N, and longitudes 87 ° and 91 ° W. It stretches 270 km (168 mi) from west -
northwest to east - southeast and 142 km (88 mi) north to south, with a total area of 21,041 km (8,124 sq mi). As the smallest country in continental America,
El Salvador is affectionately called Pulgarcito de America (the ``Tom Thumb of the Americas ''). The highest point in El Salvador is Cerro El Pital, at 2,730
metres (8,957 ft), on the border with Honduras.
</item 99>

<item 100>
Los Cabos International Airport
Los Cabos International Airport (IATA: SJD, ICAO: MMSD) is the sixth - busiest airport in Mexico, located at San José del Cabo in Los Cabos Municipality, Baja
California Sur state, Mexico.
</item 100>
=== END ITEM id=e6d01c845a791946 ===
