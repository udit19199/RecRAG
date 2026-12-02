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

=== ITEM id=d4f1ee9f9c7a61e8 ===
Gold sentences and facts:
Sentence 0: The Church of the Guanche People (Spanish: "Iglesia del Pueblo Guanche" ) is a religious organisation, founded in 2001 in the city of San Cristóbal de La Laguna (Tenerife, Canary Islands, Spain).
  Fact 0.0: The Church of the Guanche People's Spanish name is 'Iglesia del Pueblo Guanche'.
  Fact 0.1: The Church of the Guanche People is a religious organisation.
  Fact 0.2: The Church of the Guanche People was founded in 2001.
  Fact 0.3: The Church of the Guanche People was founded in the city of San Cristobal de La Laguna.
  Fact 0.4: San Cristobal de La Laguna is in Tenerife, Canary Islands, Spain.
Sentence 1:  Tenerife is the largest and most populous island of Macaronesia.
  Fact 1.0: Tenerife is the largest island of Macaronesia.
  Fact 1.1: Tenerife is the most populous island of Macaronesia.

Retrieved items:
<item 1>
Tutuila, American Samoa’s largest island and home to 95% of its population, contains Pago Pago, the territorial capital and harbor, and Pago Pago International
Airport at Tafuna. Nearby villages include Nuʻuuli and Tafuna. The 10,000-seat Veterans Memorial Stadium is the national stadium and hosts several football
codes. Inter Island Airways serves Samoa and neighboring Pacific islands from Pago Pago. NOAA station WNG710 broadcasts weather and hazard
</item 1>

<item 2>
Hermigua
Hermigua is a town and a municipality in the northeastern part of La Gomera in the province of Santa Cruz de Tenerife of the Canary Islands, Spain.

 It is located 12 km northwest of the island's capital, San Sebastián de la Gomera.

 The Garajonay National Park covers the southern part of the municipality.
</item 2>

<item 3>
Adenocarpus viscosus
Adenocarpus viscosus is a shrubby species of flowering plant in the legume family Fabaceae, subfamily Faboideae.

 It is endemic to the Canary Islands where it is known locally as Codeso del Pico.

 It can be found above 1800 m on two of the islands, La Palma in Caldera de Tabouriente and Tenerife where it is a dominant shrub in Teide National Park and
occurs in parts of Corona Forestal Nature Park and Reserva Especial de las Palomas.
</item 3>

<item 4>
Church of the Guanche People
The Church of the Guanche People (Spanish: "Iglesia del Pueblo Guanche" ) is a religious organisation, founded in 2001 in the city of San Cristóbal de La Laguna
(Tenerife, Canary Islands, Spain).

 It aims to perpetuate and spread the pagan religion of the ancient Guanche people.
</item 4>

<item 5>
Chiguata District
Cherubs also decorate the circular cornice, along with four saints in full-length reliefs that occupy the "pechinas" of the columns that sustain the temple's
dome, which is considered one of the most original works of the colony and now visited by occasional tourists.
</item 5>

<item 6>
Chiguata District
Chiguata is a district located in the Arequipa province, 30 km away from the city of Arequipa, Peru, on the slopes of the volcano Pikchu Pikchu (where at its
summit pre-Inca worshipped remains and artifacts have been found).

 The name "chiguata" comes from the Quechua words "chiri" meaning "cold" and "wata" meaning "year" (cold all year).

 Ancient Chiguata was inhabited by the local natives until the arrival of Spanish influence in charge of the emissary Diego Hernández de Córdova in 1540.

 Soon after, the construction of a small plaza was initiated, and according to the Dominican religious order and local sources, the plaza's "Templo del Espíritu
Santo" ("Sacred Spirit temple") along with its domes and lateral cover was not begun until 1739.

 The design of the temple is quite interesting, with two angels in feathered nightwear and their arms lifted vertically, separated by twelve fringes of
rectangular flowers which add to the whole decoration of the temple.
</item 6>

<item 7>
Mactan
Mactan or Maktan is a densely populated island located a few kilometres (~1 mile) from Cebu Island in the Philippines.

 The island is part of Cebu Province and it is divided into Lapu-Lapu City and the municipality of Cordova.

 The island is separated from Cebu by the Mactan Channel which is crossed by two bridges: the Marcelo Fernan Bridge and the Mactan-Mandaue Bridge.

 The island covers some 65 km2 and is home to some 470,000 people, making it the nation's most densely populated island.

 Along with Olango Island Group, the isles are administered as 1 city and a municipality covering 75.25 km2 .
</item 7>

<item 8>
Mactan, a densely populated Cebu island, has 470,000 residents. Sino-Tibetan is a 400-plus-language family. Sikh culture intertwines faith and Punjabi heritage.
Amka is an Israeli moshav founded by Yemenite Jews. Endangered Costa Rican Maléku and Cabécar contrast with widely spoken Paraguayan Guarani.
Indigenous-language initiatives include Australia’s Ngapartji Ngapartji project. Haisla live in British
</item 8>

<item 9>
West Indies Federation
The territories that would have become part of the Federation eventually became the nine contemporary sovereign states of Antigua and Barbuda, Barbados,
Dominica, Grenada, Jamaica, Saint Kitts and Nevis, Saint Lucia, Saint Vincent and the Grenadines, and Trinidad and Tobago; with Anguilla, Montserrat, the Cayman
Islands, and Turks and Caicos Islands becoming British overseas territories.

 British Guiana (Guyana) and British Honduras (Belize) held observer status within the West Indies Federation.
</item 9>

<item 10>
Cay (volcano)
Cay is a stratovolcano in the South Volcanic Zone of the Andes in Aysén del General Carlos Ibáñez del Campo Region, Chile.

 The volcano is located 15 km northeast of the larger Maca Volcano and about 230 km of the Chile Trench at the intersection of NW-SE and NE-SW faults of the
Liquiñe-Ofqui Fault Zone.

 The volcano is composed from basalt and dacite and there is no evidence of Holocene activity.

 Below 1000m, several parasitic cones lie on the southwest flank of the volcano.
</item 10>

<item 11>
Garajonay National Park, on La Gomera in Spain, covers 40 km², spans six municipalities, and became a national park in 1981 and UNESCO World Heritage Site in
1986. Bulgaria’s Pirin National Park covers 403.56 km², reaches 2,914 m at Vihren, and has been protected since 1962 and UNESCO-listed since 1983. Spain’s
Guadarrama National Park protects nearly 34,000
</item 11>

<item 12>
Garajonay National Park
Garajonay National Park (Spanish: "Parque nacional de Garajonay" , ] ) is located in the center and north of the island of La Gomera, one of the Canary Islands
(Spain).

 It was declared a national park in 1981 and a World Heritage Site by UNESCO in 1986.

 It occupies 40 km (15 sq mi) and it extends into each of the six municipalities on the island.
</item 12>

<item 13>
Guanche mummies
Guanche mummies are the intentionally desiccated remains of members of the indigenous Guanche people of the Canary Islands.

 The majority of Guanche mummies were made during the eras prior to Spanish settlement of the area in the 15th century.

 The methods of embalming are similar to those that were used by the Ancient Egyptians, though fewer mummies remain from the Guanche due to looting and
desecration.
</item 13>

<item 14>
Tenerife
Tenerife ( ; ] ) is the largest and most populated island of the seven Canary Islands.

 It is also the most populated island of Spain, with a land area of 2034.38 km2 and 898,680 inhabitants, 43 percent of the total population of the Canary
Islands.

 Tenerife is the largest and most populous island of Macaronesia.
</item 14>

<item 15>
Gran i General Consell
The Gran i General Consell (Catalan: "Great and General Council") was the supreme political, administrative, and representative organ of the Kingdom of Majorca.

 Since the Kingdom of Majorca did not have courts, the Gran i General Consell took over most of the functions they would otherwise have had, including the role
of a representative body.

 The Gran i General Consell evolved from the Catalan municipal councils, especially that of the City of Majorca (present-day Palma de Mallorca.

 The body that was to become the Gran i General Consell was founded in 1249, and the Consell was abolished on 22 July 1718 by Philip V, empowered by the Nova
Planta Decree of Majorca and Ibiza (28 November 1715).

 At the same time, all other separate Majorcan institutions were dissolved.
</item 15>

<item 16>
Roque Cinchado
The Roque Cinchado is a rock formation, regarded as emblematic of the island of Tenerife (Canary Islands, Spain).

 It lies within the Teide National Park (a World Heritage Site) in the municipality of La Orotava, near the volcano of the same name, in the heart of the
island.

 The Roque Cinchado is one of the largest in the world by altitude, for the entire park totals more than 2000 metres.
</item 16>

<item 17>
Tutuila
Tutuila is the largest and the main island of American Samoa in the archipelago of Samoan Islands.

 It is the third largest island in the Samoan Islands chain of the Central Pacific located roughly 4000 km northeast of Brisbane, Australia and over 1200 km
northeast of Fiji.

 It contains a large, natural harbor, Pago Pago Harbor, where Pago Pago, the capital of American Samoa is situated.

 Pago Pago International Airport is also located on Tutuila island.

 Its land expanse is about 68% of the total land area of American Samoa and with 56,000 people accounts for 95% of its population.

 The island has six terrestrial and three marine ecosystems.
</item 17>

<item 18>
Hermigua, on northeastern La Gomera, lies 12 km from the island capital; Garajonay National Park covers its south. Tenerife, the Canaries’ largest and most
populous island, contains Teide National Park and the emblematic Roque Cinchado. Guanche mummies preserve pre-Spanish indigenous remains; a Guanche pagan
organization was founded in La Laguna in 2001. Chile’s Cay is an apparently inactive stratovolcano; Penco
</item 18>

<item 19>
Teide National Park
Teide National Park (Spanish: "Parque nacional del Teide" , ] ) is a national park located in Tenerife (Canary Islands, Spain).
</item 19>

<item 20>
Mactan, Philippines, is a densely populated 65-km² island of about 470,000, divided between Lapu-Lapu City and Cordova and linked to Cebu by two bridges.
Norway’s Bjørnøya is mainland-connected by causeway; Loppa’s 1953 church seats 150. Estonia’s Vilsandi is a 9-km² bird refuge and national-park island. Other
entries describe Nova Scotia’s Catcha Lake;
</item 20>
=== END ITEM id=d4f1ee9f9c7a61e8 ===

=== ITEM id=3fcfce4aef7a20a3 ===
Gold sentences and facts:
Sentence 0: Paul Clyne was the District Attorney of Albany County, New York from January 2001 through December 2004.
  Fact 0.0: Paul Clyne was the District Attorney of Albany County, New York.
  Fact 0.1: Paul Clyne held this office from January 2001.
  Fact 0.2: Paul Clyne held this office through December 2004.
Sentence 1: P. David Soares (born October 26, 1969, Brava, Cape Verde) is the Albany County, N.Y. District Attorney.
  Fact 1.0: P. David Soares was born on October 26, 1969.
  Fact 1.1: P. David Soares was born in Brava, Cape Verde.
  Fact 1.2: P. David Soares is the District Attorney of Albany County, New York.

Retrieved items:
<item 1>
James Dooley (composer)
James Michael "Jim" Dooley (born August 22, 1976 in New York City, New York) is an American film score composer.

 Dooley studied music at New York University, majoring in music composition.

 After finishing the university he moved to Los Angeles, where he studied music with prolific film score composers Christopher Young, Elmer Bernstein and
Leonard Rosenman.

 In 1999, he started working for Hans Zimmer as his chief technical assistant.

 He works in Santa Monica, in Hans Zimmer's film music studio Remote Control Productions (formerly "Media Ventures").

 He composed, arranged, and orchestrated music for films like "" and "The Da Vinci Code".

 He also composed music for "inFAMOUS 2", the Epic Mickey series and worked with Celldweller and Tarja Turunen.

 He released his debut album, "Veiled Nation", in 2013.
</item 1>

<item 2>
David Soares
P. David Soares (born October 26, 1969, Brava, Cape Verde) is the Albany County, N.Y. District Attorney.

 He is a Democrat.
</item 2>

<item 3>
Catfish and the Bottlemen
Catfish and the Bottlemen are a British rock band, formed in Llandudno, Wales in 2007.

 Their debut album, "The Balcony", reached number 10 in the UK Albums Chart and achieved Platinum status on 30 December 2016.

 The band have toured in South America, Japan, UK, Europe, North America, and Australia and have featured in a number of festivals including Lollapalooza,
Glastonbury, Latitude, Community festival, Reading and Leeds, T in the Park, Governors Ball and Bonnaroo.

 They won a Brit Award for British Breakthrough act on 24 February 2016.

 On 27 May 2016, they released their second album, "The Ride".
</item 3>

<item 4>
Kinetic Records
Kinetic Records was a New York City-based record label founded by Steve Lau (founding member of Sire Records act the Ocean Blue), that launched the careers of
artists and DJs such as Paul Oakenfold, BT, Ray Munns, Deepsky, Kosheen, Tilt, Timo Maas, Grace, Sandra Collins, Billy Thermal, Binary Finary, and Shpongle.

 Other successful artists on the label included Ash, Sasha and John Digweed, South, Faithless, DJ DAN, LTJ Bukem, Dario G, Luomo, Infected Mushroom, Max Graham,
Dave Ralph Music Instructor, and Hybrid.

 It was also well known for its Tranceport series, of which Paul Oakenfold's first installment is considered to be the breakthrough record for the trance genre
with the highest sales of any mix compilation.

 The release of Sasha's Airdrawndagger and Sasha and Digweed's mix compilation "Communicate" were also big releases for the label.

 Kinetic was the exclusive distributor of the Perfecto label in the US as well as the Another Late Night compilation series, which featured Howie B., Fila
Brazillia, and Rae and Christian.
</item 4>

<item 5>
Paul Clyne
Paul Clyne was the District Attorney of Albany County, New York from January 2001 through December 2004.

 A graduate of Albany Law School, he spent about 14 years as an assistant district attorney, before he was tapped by local politicians to replace the retiring
District Attorney, Sol Greenberg.

 He was defeated for re-election by David Soares, first in the Democratic Party primary election in September 2004, and then in the general election in November
2004, in which he ran on an independent line.

 After a stint teaching at the New York Prosecutors Institute, he went into private practice as a criminal defense attorney in 2007, with an office in Albany,
New York.
</item 5>

<item 6>
Peter Sloly
Peter John M. Sloly, {'1': ", '2': ", '3': ", '4': "} (born 5 August 1966) is a former Deputy Chief of the Toronto Police Service (Divisional Policing Command
and Operational Support Command 2009-2016) and was a member of the Toronto Police for 27 years.

 He is also a former soccer player who earned 1 cap for the Canadian national side in 1985.

 He attended McMaster University, and after retiring as a player became a police officer eventually rising to the position of deputy chief on 22 September 2009.

 In 2015, he was considered a serious candidate to succeed Bill Blair as Chief of Police but was passed over in favour of Mark Saunders.
</item 6>

<item 7>
Skip Bolen
Skip Bolen is a Southern photographer of musicians, architecture, lifestyle and the culture of New Orleans.

 Born in Lafayette, Louisiana, he moved to New Orleans where he began his publishing career as a designer and art director.

 After moving to New York City, he began working at "House & Garden," renamed "HG," as Senior Designer in January 1988 with Anna Wintour and Alexander Liberman
at Condé Nast Publications.

 Spending evenings in jazz clubs, he began photographing jazz musicians in New York City and often when he regularly returned to New Orleans.

 After three years at Condé Nast Publications in New York City, he returned to New Orleans to pursue his jazz photography full-time.

 In 1998, he moved to Los Angeles where he became art director of House of Blues for seven years while photographing at night and weekends.

 He continued photographing jazz musicians and had his first major solo exhibition at the Jazz Bakery in Los Angeles on August 9, 2002.

 On July 4, 2006, he returned to New Orleans to pursue photography full-time documenting the recovery and rebuilding of New Orleans since Hurricane Katrina,
documenting the jazz scene, night-time photography and other photographic projects.
</item 7>

<item 8>
Wayne Coles-Janess
Wayne Coles-Janess is an Australian producer, writer and director of drama and documentary film and TV programs.

 Based in Melbourne, Australia, he has produced documentaries about frontier places in the country.

 He has also made some documentaries in several international locations, including during times of war.
</item 8>

<item 9>
Richard Pleasance
Richard Arnold Pleasance is an Australian rock musician and producer.

 He was a founding member of Boom Crash Opera on guitar, bass guitar, vocals and as a songwriter in 1985; they released three albums before Pleasance left in
1992.

 Their hit Australian Recording Industry Association (ARIA) singles, "Great Wall" (No. 5, 1986) and "Onion Skin" (No. 11, 1989) were co-written by Pleasance,
who also co-produced their second album, "These Here Are Crazy Times" (No. 10, 1989).

 His debut solo release, "Galleon" received four nominations at the ARIA Music Awards for 1992.

 Pleasance composed the theme music for Australian television series, "SeaChange" (1998–2001), for 2006 feature film "Kenny" and more recently he composed the
theme music for the prison drama series "Wentworth".

 Pleasance is married to Michelle and, as from May 2009, he was living in Hepburn Springs, Victoria where he has a recording studio.
</item 9>

<item 10>
Doug Clifford
Douglas "Cosmo" Clifford (born April 24, 1945 in Palo Alto, California) is an American drummer, best known as a founding member of Creedence Clearwater Revival.

 After the group dissolved in the early 1970s, Clifford released a solo album and later joined CCR bassist Stu Cook in the Don Harrison Band.

 In 1995, Clifford and Cook formed the band Creedence Clearwater Revisited, performing live versions of Creedence Clearwater Revival songs.
</item 10>

<item 11>
Myron (duo)
Myron is a Swiss pop-rock duo based singing in English language and made up of lead singer Emanuel "Manu" Gut (also widely known by his stage name Manu-L) and
songwriter, guitarist and bass player Chris Haffner.

 The two met while working as studio musicians and they formed the band in 2003, in Basel, Switzerland.

 The band signed with Columbia Records of Sony BMG in 2007, and has released four albums and a number of singles that charted in Switzerland, with the single
"One Step Closer" being their biggest hit.

 The duo's sound is primarily soft contemporary rock with a definite melodic twist, and soul and pop/country influences.

 The duo that performs its concerts with a full live band including drummer, guitarist and keyboardist is signed to the Columbia Records label, part of Sony
Music Entertainment.
</item 11>

<item 12>
Blitz Kids
The Blitz Kids were a group of young people who frequented the weekly Blitz club-night in Covent Garden, London in 1979-80, and are credited with launching the
New Romantic subcultural movement.

 It was Andrew Czezowski (Ex manager of The Damned) and Susan Carrington who went on to start The Roxy club with Barry Jones that introduced Steve Strange and
Rusty Egan to the Blitz in Covent Garden, which started the New Romantic Movement.

 Among the many attendees were Rusty Egan, Steve Strange, Boy George, Marilyn, Alice Temple, Perri Lister, Princess Julia, Philip Sallon, Carl Teper and Martin
Degville (later to be the frontman of Tony James' Sigue Sigue Sputnik).

 Crucially, the club lay between two art colleges (St Martin's School and Central School) and became a testbed for student fashion designers who set London
ablaze during the 1980s.
</item 12>

<item 13>
Clinton Walker
Clinton Walker (born 1957) is an Australian writer, best known for his works on popular music but with a broader interest in social and cultural history and
theory.

 Sydney's "Sun-Herald" has called him "our best chronicler of Australian grass-roots culture."

 He has always been ahead of the curve.

 As "Rhythms" magazine said in 2015, "Like many of Walker’s projects, "Buried Country" was at least a decade ahead of its time," and as such he is remarkable as
a critic who has exerted a pro-active impact on Australian music and its development; groundbreaking books like "Inner City Sound" (1981) and "Buried Country"
(2000) especially have informed and inspired successive generations of musicians.

 Similarly, while he found best-selling success as Bon Scott's biographer, Walker's non-music books like "Football Life" (1998) and "Golden Miles" (2005) have
innovatively offered an appreciation of subjects hitherto hardly deemed worthy of serious consideration.
</item 13>

<item 14>
Cosmic Dust (band)
Cosmic Dust, also known as the Cosmic Dust Fusion Band, is an instrumental jazz band formed in 1990 by Jim Templeton.

 The band was the first well-known group that guitarist Myles Kennedy played in.

 The original lineup consisted of Jim Templeton on keyboard, Gary Edighoffer on saxophone, Clipper Anderson on double bass, Myles Kennedy on guitar, and Scott
Reusser on drums.

 Kennedy eventually left the band and went on to become the lead vocalist/lead guitarist for a jazz fusion group called Citizen Swing and later an alternative
rock band called The Mayfield Four.

 Kennedy is now fronting and playing guitar for the hard rock/alternative metal band Alter Bridge, which he helped form with Creed members Mark Tremonti, Scott
Phillips, and Brian Marshall in 2004, and is also the lead vocalist for Slash's solo band on tour.
</item 14>

<item 15>
Scott Treleaven
Scott Treleaven is a Canadian artist whose work employs a variety of media including collage, film, video, drawing, photography and installation.
</item 15>

<item 16>
City Cruises
City Cruises is a public limited company that operates scheduled public sightseeing cruises on the River Thames in London, serving Westminster, London Eye,
Tower and Greenwich piers every day throughout the year.

 It operates the services mainly using purpose-built wheelchair-accessible 'RiverLiner' vessels, which have a large open top deck and enclosed lower saloon with
panoramic windows and bars, backed up by some ex-Paris single-deck conservatory-style sightseeing boats.

 The company also owns a number of other boats with which it provides a variety of private charter and waterage services on the River Thames.

 City Cruises owns the London Showboat brand, under which it operates an evening dinner, cabaret and dance cruise from Westminster Pier throughout the year, and
also owns and operates the Restaurant Ship Hispaniola, which is permanently moored alongside Victoria Embankment close to Embankment Underground station in
central London.
</item 16>

<item 17>
Laurent Manrique
Laurent Manrique (born March 30, 1966) is a French restaurateur and Michelin-starred chef.

 Currently overseeing projects in New York and San Francisco, Laurent has extensive professional experience in both locales.

 He was the Corporate Executive Chef of Aqua, an upscale seafood restaurant in San Francisco, where he earned 2 Michelin stars in 2006, the first time Michelin
came to the San Francisco Bay Area, and again in 2007 and 2008.

 Upon his departure in 2009, the restaurant lost its Michelin status.

 For several years, he has overseen the Cafe de la Presse, located on the corner of Bush Street and Grant Avenue, as well as two wine bars: Blanc et Rouge and
Rouge and Blanc.

 In New York, he recently opened Millesime, a seafood brasserie in the Carlton Hotel.
</item 17>

<item 18>
Stewart Spiers
Stewart Spiers was a small but innovative firm of plane-makers in Scotland, founded first of all in Ayr in Ayrshire and continuing under the registered name of
Stewart Speirs Ltd ["sic"] in Paisley, Renfrewshire, from c. 1933 until its demise in the mid to late 1930s.

 Like the Glasgow firm of Alexander Mathieson & Sons, Spiers benefited hugely from the thriving industries on the Firth of Clyde in the latter half of the
nineteenth century.
</item 18>

<item 19>
Paul Soniat
Paul Soniat is the Director of the New Orleans City Park Botanical Gardens.

 He was born at the old Touro Hospital in New Orleans.

 His family has been in New Orleans since 1727 and he grew up and later lived on the street bearing his family name.

 Paul is a self-taught piano player, and has released two CDs, absorbing the sights, sounds, and flavor of New Orleans.

 His first CD, titled "Born in New Orleans", was released in April 2005.

 His second CD was released after Hurricane Katrina hit the Gulf coast and the New Orleans' levees failed.

 This second CD is appropriately titled "Below the Water Line".
</item 19>

<item 20>
RPA &amp; The United Nations of Sound
RPA & The United Nations of Sound are a British alternative rock band formed by vocalist Richard Ashcroft, former lead singer of The Verve.

 Ashcroft announced the formation of the band (which is a pseudonym more than a real band) and presented the video of the first single, "Are You Ready?"

, on 18 January 2010 in an exclusive premiere on the "NME" website.

 "Are You Ready?"

 was released only in the UK on 1 April 2010 in a limited edition 12" vinyl.

 On 9 April 2010 the band released a fanclub-only track, "Third Eye (Colombus Circle)".

 In the first two weeks of June Ashcroft and his musicians completed a European tour (Ancona, Paris, Berlin, Cologne, Amsterdam, Manchester and London), then
they played in Tokyo and Osaka on 7–8 August 2010 during the Summer Sonic Festival 2010 and also in Melbourne and Sydney respectively on 30 July and 31 July.

 The band played in Australia also during the Splendour in the Grass Festival in late July.
</item 20>
=== END ITEM id=3fcfce4aef7a20a3 ===

=== ITEM id=82b28ece7f794abc ===
Gold sentences and facts:
Sentence 0: Milium (vernacular name milletgrass) is a genus of Eurasian, North American, and North African plants in the grass family.
  Fact 0.0: Milium's vernacular name is milletgrass.
  Fact 0.1: Milium is a genus of plants in the grass family.
  Fact 0.2: Milium plants are Eurasian, North American, and North African.
Sentence 1: Eucommia is a genus of small trees now native to China, with a fossil record that shows a much wider distribution.
  Fact 1.0: Eucommia is a genus of small trees.
  Fact 1.1: Eucommia trees are now native to China.
  Fact 1.2: The fossil record of Eucommia shows a much wider distribution.
Sentence 2:  The single living species, "Eucommia ulmoides", is near threatened in the wild, but is widely cultivated in China for its bark, and is highly valued in herbology such as traditional Chinese medicine.
  Fact 2.0: Eucommia has a single living species, Eucommia ulmoides.
  Fact 2.1: Eucommia ulmoides is near threatened in the wild.
  Fact 2.2: Eucommia ulmoides is widely cultivated in China for its bark.
  Fact 2.3: Eucommia ulmoides is highly valued in herbology, such as traditional Chinese medicine.

Retrieved items:
<item 1>
Wild boar
The wild boar ("Sus scrofa"), also known as the wild swine or Eurasian wild pig, is a suid native to much of Eurasia, North Africa, and the Greater Sunda
Islands.

 Human intervention has spread its distribution further, making the species one of the widest-ranging mammals in the world, as well as the most widely spread
suiform.

 Its wide range, high numbers, and adaptability mean that it is classed as least concern by the IUCN and it has become an invasive species in part of its
introduced range.

 The animal probably originated in Southeast Asia during the Early Pleistocene, and outcompeted other suid species as it spread throughout the Old World.
</item 1>

<item 2>
Lithocarpus
Lithocarpus is a genus in the beech family Fagaceae, differing from "Quercus" in the erect spikes of insect-pollinated male flowers and the short styles with
punctate stigmas on the female flowers.

 The World Checklist (see link below) accepts 334 species, though some other texts suggest as few as 100 species.

 About 100 Asian species of the genus were formerly treated in the genus "Pasania".

 All are native to east and southeast Asia.

 These Asian species do not have a well-known English vernacular name, though the generic term stone oak has been proposed.
</item 2>

<item 3>
Phyteuma
Phyteuma is a genus of flowering plants in the family Campanulaceae, native to Europe and Morocco.
</item 3>

<item 4>
Genoplesium
Genoplesium commonly known as midge orchids, is a genus of about 50 species of flowering plants in the orchid family, Orchidaceae and is found in Australia, New
Zealand and New Caledonia.

 Midge orchids are terrestrial herbs with a single leaf at the base of the plant.

 They are similar to orchids in the genus "Prasophyllum" in that plants without flowers have a hollow, onion-like leaf.

 The flowers are small but often scented and attractive to their insect pollinators.

 There is disagreement about which species belong to this genus and some taxonomists suggest that most belong in the genus "Corunastylis".
</item 4>

<item 5>
Ocimum
Ocimum is a genus of aromatic annual and perennial herbs and shrubs in the family Lamiaceae, native to the tropical and warm temperate regions of all 6
inhabited continents, with the greatest number of species in Africa.

 Its best known species are the cooking herb Cooking basil, "O. basilicum" and the medicinal herb Tulsi (holy basil), "O. tenuiflorum".
</item 5>

<item 6>
Eryngium
Eryngium is a genus of flowering plants in the family Apiaceae.

 There are about 250 species.

 The genus has a cosmopolitan distribution, with the center of diversity in South America.

 Common names include eryngo and amethyst sea holly (though the genus is not related to the true hollies, "Ilex").
</item 6>

<item 7>
Lithocarpus glaber
Lithocarpus glaber, the Japanese oak, is a tree species in the genus "Lithocarpus" found in Japan, China and Taïwan.
</item 7>

<item 8>
Bothriochloa ischaemum
Bothriochloa ischaemum is a species of perennial grass in the family Poaceae, found throughout much of the world.

 It is commonly known as yellow bluestem.

 Two varieties are recognized, of which "Bothriochloa ischaemum" var.

 "ischaemum" is native to Europe, Asia, and Africa and naturalized elsewhere, and var.

 "songarica" is native to Asia and naturalized elsewhere.

 Var.

 "songarica" is an invasive weed in Texas, where it is known as "King Ranch bluestem"; it has displaced native grasses in large areas of central and south
Texas.
</item 8>

<item 9>
Myrsine
Myrsine is a genus of flowering plants in the family Primulaceae.

 It was formerly placed in the family Myrsinaceae before this was merged into the Primulaceae.

 It is found nearly worldwide, primarily in tropical and subtropical areas.

 It contains about 200 species, including several notable radiations, such as the matipo of New Zealand and the kōlea of Hawaiʻ i (the New Zealand "black
matipo", "Pittosporum tenuifolium", is not related to "Myrsine").

 In the United States, members of this genus are known as colicwood.

 Some species, especially "M. africana", are grown as ornamental shrubs.
</item 9>

<item 10>
Coronilla
The genus Coronilla contains about 20 species of flowering plants native to Europe and North Africa.
</item 10>

<item 11>
Consul fabius
Consul fabius, the tiger leafwing, is the most common and well known species of the genus "Consul" of subfamily Charaxinae in the brush-footed butterfly family
(Nymphalidae).

 It is found all over the Neotropics.
</item 11>

<item 12>
Eucryphia
Eucryphia is a small genus of trees and large shrubs native to the south temperate regions of South America and coastal eastern Australia.

 Sometimes placed in a family of their own, the Eucryphiaceae, more recent classifications place them in the Cunoniaceae.

 There are seven species, two in South America and five in Australia, and several named hybrids.

 They are mostly evergreen though one species ("E. glutinosa") is usually deciduous.
</item 12>

<item 13>
Eucommia
Eucommia is a genus of small trees now native to China, with a fossil record that shows a much wider distribution.

 The single living species, "Eucommia ulmoides", is near threatened in the wild, but is widely cultivated in China for its bark, and is highly valued in
herbology such as traditional Chinese medicine.
</item 13>

<item 14>
Ardisia
Ardisia (coralberry or marlberry) is a genus of flowering plants in the family Primulaceae.

 It was in the former Myrsinaceae family now recognised as the myrsine sub-family Myrsinoideae.

 They are distributed in the Americas, Asia, Australia, and the Pacific Islands, mainly in the tropics.

 There are 400 to 500 species.
</item 14>

<item 15>
Milium (plant)
Milium (vernacular name milletgrass) is a genus of Eurasian, North American, and North African plants in the grass family.
</item 15>

<item 16>
Eriogonum
Eriogonum is the scientific name for a genus of flowering plants in the family Polygonaceae.

 The genus is found in North America and is known as wild buckwheat.

 This is a highly species-rich genus, and indications are that active speciation is continuing.

 It includes some common wildflowers such as the California buckwheat ("Eriogonum fasciculatum").
</item 16>

<item 17>
Alopecurus
Alopecurus, or foxtail grass, is a common and widespread genus of plants in the grass family.

 It is common across temperate and subtropical parts of Eurasia, northern Africa, and the Americas, as well as naturalized in Australia and on various islands.
</item 17>

<item 18>
Deutzia
Deutzia ( or ) is a genus of about 60 species of flowering plants in the family Hydrangeaceae, native to eastern and central Asia (from the Himalayas east to
Japan and the Philippines), and Central America and also Europe.

 By far the highest species diversity is in China, where 50 species occur.
</item 18>

<item 19>
Oak
An oak is a tree or shrub in the genus Quercus ( ; Latin "oak tree") of the beech family, Fagaceae.

 There are approximately 600 extant species of oaks.

 The common name "oak" also appears in the names of species in related genera, notably "Lithocarpus" (stone oaks), as well as in those of unrelated species such
as "Grevillea robusta" (silky oaks) and the Casuarinaceae (she-oaks).

 The genus "Quercus" is native to the Northern Hemisphere, and includes deciduous and evergreen species extending from cool temperate to tropical latitudes in
the Americas, Asia, Europe, and North Africa.

 North America contains the largest number of oak species, with approximately 90 occurring in the United States, while Mexico has 160 species of which 109 are
endemic.

 The second greatest center of oak diversity is China, which contains approximately 100 species.
</item 19>

<item 20>
Colocasia
Colocasia is a genus of flowering plants in the family Araceae, native to southeastern Asia and the Indian subcontinent.

 Some species are widely cultivated and naturalized in other tropical and subtropical regions.

 Common names include tarul, karkala ko ganu, elephant-ear, taro, cocoyam, dasheen, chembu, champadhumpa, shavige gadde, and eddoe.

 Elephant-ear and cocoyam are also used for some other large-leaved genera in the Araceae, notably "Xanthosoma" and "Caladium".

 The generic name is derived from the ancient Greek word "kolokasion", which in the Greek botanist Dioscorides (1st century AD) meant the edible roots of both
"Colocasia esculenta" and "Nelumbo nucifera".

 It is thought that the edible roots of "Colocasia esculenta" have been cultivated in Asia for more than ten thousand years.

 The species "Colocasia esculenta" is an invasive species in wetlands along the American Gulf coast, where it threatens to displace native wetland plants.
</item 20>
=== END ITEM id=82b28ece7f794abc ===

=== ITEM id=413a349031417a2c ===
Gold sentences and facts:
Sentence 0:  He played three seasons for the Philadelphia Eagles (1940) and the Pittsburgh Steelers (1941–1942).
  Fact 0.0: The player played three seasons for the Philadelphia Eagles.
  Fact 0.1: The player's Philadelphia Eagles seasons are listed as 1940.
  Fact 0.2: The player played for the Pittsburgh Steelers.
  Fact 0.3: The player's Pittsburgh Steelers seasons are listed as 1941-1942.
Sentence 1:  He was drafted by the Philadelphia Eagles in the second round of the 2008 NFL Draft, and played for the Washington Redskins for three seasons after his departure from the Eagles.
  Fact 1.0: The player was drafted by the Philadelphia Eagles.
  Fact 1.1: The player was drafted in the second round of the 2008 NFL Draft.
  Fact 1.2: The player played for the Washington Redskins for three seasons.
  Fact 1.3: The player played for the Washington Redskins after leaving the Eagles.

Retrieved items:
<item 1>
Dallas Texans (NFL)
The Dallas Texans played in the National Football League (NFL) for one season, 1952, with a record of 1–11.

 The team is considered one of the worst teams in NFL history, both on (lowest franchise winning percentage) and off the field.

 The team was based first in Dallas, then Hershey, Pennsylvania, and Akron, Ohio, during its only season.

 The Texans were the last NFL team to fold.

 Many players on the 1952 roster went to the new Baltimore Colts franchise in 1953.

 The American Football League (AFL) had a 1960 charter member named the Dallas Texans (who later became the Kansas City Chiefs), but the AFL Texans have no
relationship with the earlier NFL team.
</item 1>

<item 2>
Verlon Biggs
Verlon Marion Biggs (March 16, 1943 – June 7, 1994) was an American football defensive end in the American Football League and National Football League.

 He played for the New York Jets (AFL) in Super Bowl III, but felt he didn't receive enough credit for the Jets' playoff win against the Oakland Raiders in the
AFL Championship Game that launched them into the Super Bowl.

 He played well but sulked until 1970, demanded more money, and wound up signing with Vince Lombardi's Washington Redskins of the NFL.

 Always a dominating defensive end, Verlon solidified George Allen's defense (Allen replaced Lombardi upon his death in July 1970) and led the Redskins into
Super Bowl VII.

 His nickname with the Redskins was "dirty Biggs" because of his extremely physical style of play.
</item 2>

<item 3>
Damon Allen
Damon Allen (born July 29, 1963) is a former professional quarterback who played in the Canadian Football League.

 He is currently second in all-time professional football passing yards and second in all-time CFL passing yards after he was surpassed for first place by the
Montréal Alouettes' Anthony Calvillo on October 10, 2011.

 He is pro-football's combined passing & rushing leader with a total of 84,301 yards.

 Allen retired as professional football's all-time leading passer with 72,381 passing yards after he surpassed Warren Moon's total of 70,553 yards (in both the
CFL and NFL combined) on September 4, 2006 in the annual Labour Day Classic.

 He also retired in third place in all-time CFL rushing yards with 11,920 yards, behind Mike Pringle and George Reed.

 The 2007 season marked Allen's twenty-third season in the CFL and he officially announced his retirement on May 28, 2008 at age 44.

 Allen is the younger brother of Pro Football Hall of Famer Marcus Allen.
</item 3>

<item 4>
1986 Tampa Bay Buccaneers season
The 1986 Tampa Bay Buccaneers season began with the team trying to improve on an 2–14 season.

 This was one of the worst seasons in franchise history.

 There is some sentiment that the 1986 team was even worse than the winless team of 1976, and the 473 points conceded was not beaten by any NFL team until the
2001 Indianapolis Colts gave up 486.

 The Buccaneers selected Bo Jackson with the top pick in the draft, but were unable to convince him to join the team.

 Three weeks after the draft, Jackson signed a three-year baseball contract with the Kansas City Royals.

 Despite holding four of the first forty selections in the draft, and the presence of a great influx of fresh talent from defunct USFL teams, the Buccaneers
were unable to find any impact players in either the draft or free agency.

 They entered the season with a roster nearly identical to the previous season's 2–14 team.
</item 4>

<item 5>
Graph query row:
person: Don Looney
relationship: MEMBER_OF
team: Philadelphia Eagles
otherPerson: DeSean Jackson
otherRelationship: MEMBER_OF
</item 5>

<item 6>
2,000-yard club
The 2,000-yard club is a group of seven National Football League (NFL) running backs that have rushed for 2,000 or more yards in a season.

 These seven rushing seasons rank as the highest single-season rushing totals in NFL history, and reaching the 2,000-yard mark is considered a significant
achievement for running backs.

 No running back has yet achieved this feat twice.

 The first 2,000-yard season was recorded in 1973 by Buffalo Bills running back O.J. Simpson.

 He is the only player to have surpassed 2,000 yards in a 14-game season, as all others occurred in 16-game seasons; he finished the season with 2,003 rushing
yards, averaging six yards per carry and an NFL-record 143.1 rushing yards per game.

 Los Angeles Rams running back Eric Dickerson, who had broken the single-season rookie rushing record in 1983, recorded the second 2,000-yard season in 1984.

 Dickerson rushed for 2,105 yards, the current NFL rushing record, and averaged 131.6 rushing yards per game.
</item 6>

<item 7>
DeSean Jackson
DeSean William Jackson (born December 1, 1986) is an American football wide receiver for the Tampa Bay Buccaneers of the National Football League (NFL).

 He played college football for the University of California, Berkeley, where he was recognized as a consensus All-American.

 He was drafted by the Philadelphia Eagles in the second round of the 2008 NFL Draft, and played for the Washington Redskins for three seasons after his
departure from the Eagles.

 Jackson has been selected to the Pro Bowl three times, and was the first player selected to the Pro Bowl at two different positions in the same year when he
was named to the 2010 Pro Bowl as a wide receiver and return specialist.
</item 7>

<item 8>
Glen Steele
James Lendale Steele, Jr. ( ; born October 4, 1974) is a former professional American football defensive lineman who played his entire six-year National
Football League career with the Cincinnati Bengals who drafted him in the 1998 NFL Draft.

 He is also former All-American defensive end for the University of Michigan Wolverines football team and was a member of the undefeated national champion 1997
Michigan Wolverines football team.
</item 8>

<item 9>
Alec Gibson
Alec Raymond Gibson (born December 9, 1963 in Columbus, Ohio) is a former American football defensive end in the National Football League for the Washington
Redskins.

 Gibson played in three games for the Washington Redskins in 1987.

 The Washington Redskins went 3-0 during the strike.

 Defeating the St. Louis Cardinals, New York Giants, and Dallas Cowboys.

 Gibson caused Hall of Famer Tony Dorsett to fumble the football twice on Monday Night Football in Dallas the last replacement game played in 1987.

 He played college football at Ventura Junior College where he was an All-American defensive tackle and at the University of Illinois as a defensive end.

 In 1988, he played Arena football for the New York Knights.

 Gibson played 11 of 12 games before injuring his right knee (ACL) which put an end to his career.
</item 9>

<item 10>
1976 Los Angeles Rams season
The 1976 Los Angeles Rams season was the team's 39th year with the National Football League and the 31st season in Los Angeles.

 The Rams continued their dominance of the NFC West, winning their 4th straight division title as well as their 4th straight playoff berth.

 After a record setting 1975 season in which their defense was nearly untouchable, the Rams were picked by many to win the Super Bowl.

 Despite not improving on its 12-2 record from 1975, the team continued to be one of the best in the NFL.

 This Rams team is quite notable for setting many records during the season.

 One good notable record was breaking the franchise record for points scored in a game with 59 in a 59-0 devouring of the Atlanta Falcons.

 The Rams would ultimately have another year of success, finishing 10-3-1.

 In the playoffs, they would beat Dallas 14-12 in the Divisional Round of the playoffs.

 However, the Rams would lose the NFC Championship game to the Minnesota Vikings 24-13.
</item 10>

<item 11>
Miracle at the New Meadowlands
The Miracle at the New Meadowlands, also called "New Miracle at the New Meadowlands and "Miracle at the Meadowlands II" is the term used by sportscasters and
Philadelphia Eagles fans to refer to an improbable come-from-behind win by the Philadelphia Eagles over rival team the New York Giants at New Meadowlands
Stadium on December 19, 2010.

 The game was a crucial one in the context of the season, played between two divisional rivals in Week 15 of the 2010 NFL season.

 With just under eight minutes to play in the fourth quarter, the Eagles trailed the Giants by 21 points.

 They went on to score four unanswered touchdowns in the final seven minutes and 28 seconds of play, including a punt returned for a touchdown by DeSean Jackson
as time expired.

 Jackson became the first player in NFL history to win a game by scoring on a punt return as time expired.

 The win allowed the Eagles to progress to the 2010 NFL playoffs, where they lost to eventual Super Bowl champion Green Bay.
</item 11>

<item 12>
Paul Smith (defensive end)
Paul Edward Smith (August 13, 1945 – March 14, 2000) was a collegiate and professional American football defensive end.

 Smith was selected in the 1968 Common Draft by the American Football League's Denver Broncos and played in the National Football League for the Broncos and
Washington Redskins.
</item 12>

<item 13>
Jim O'Brien (American football)
Jim O'Brien (born February 2, 1947) is a former American football placekicker in the National Football League.

 He played for the Baltimore Colts from 1970 to 1972 and the Detroit Lions in 1973.

 He also played wide receiver, catching the bulk of his career passes during the 1972 season while still performing his kicking duties.

 His short career was less than stellar, posting a 55.6 percentage making 60 of 108 field goal attempts.

 His shining moment came in the closing moments of Super Bowl V in January 1971, where he kicked a 32-yard field goal with only five seconds remaining in the
game to break a tie and give the Colts the victory over the Dallas Cowboys 16–13.

 Before kicking the field goal, teammates saw that O'Brien was so nervous, he tried to take some of the artificial turf off the field to figure out the wind,
thinking the field was regular grass.

 Because of his singular moment kicking the Super Bowl-winning field goal, NFL Films named him the #9 "One-Hit Wonder" of all time.
</item 13>

<item 14>
Michael Ola
Michael Ola (born April 19, 1988) is an American football offensive tackle for the Buffalo Bills of the National Football League (NFL).

 He played college football at Hampton University and attended Riverdale High School in Riverdale, Georgia.

 He has also been a member of the Jacksonville Sharks, Montreal Alouettes, Miami Dolphins, Chicago Bears, San Diego Chargers, Detroit Lions, Seattle Seahawks
and New York Giants.
</item 14>

<item 15>
Bob Maddox
Robert "Bob" Earl Maddox (born May 2, 1949 in Frederick, Maryland) is a former professional American football defensive lineman in the National Football League.

 He played college football at Frostburg State College, where he played defensive tackle and defensive end.

 He then was drafted in the 7th round by the Cincinnati Bengals in the 1973 NFL Draft.

 He went on to play for the Kansas City Chiefs for two years afterwards.

 He was also illegally drafted by the San Francisco 49ers in the 15th round of the 1972 NFL Draft.
</item 15>

<item 16>
Skip Peete
Skip Peete (born January 30, 1963) is an American football coach who serves as the current running backs coach for the Los Angeles Rams of the National Football
League (NFL).

 Prior to the Rams, he coached running backs for the Chicago Bears, Dallas Cowboys, and Oakland Raiders.

 He also has experience in college, coaching running backs for two years at UCLA, wide receivers at Michigan State and Rutgers, and both running backs and wide
receivers at the University of Pittsburgh.
</item 16>

<item 17>
Brooklyn Dodgers (NFL)
Later co-owner and partner Dan Topping (1912–1974), pulled the Tigers team out of the old NFL in 1946 and placed it in the newly established rival professional
league – the All-America Football Conference, which shortly lasted until 1949 until several stronger teams from the AAFC merged with and entered a reorganized
NFL in 1950.

 It lasted until 1970 with the NFL-AFL (third) merger following the establishment of the first "Super Bowl" inter-league national championship game three years
before with the old NFL champions playing the victors of the latest rival fourth incarnation of the American Football League IV, formed in 1960 (now the
American Football Conference (AFC).
</item 17>

<item 18>
Wilbert Montgomery
Wilbert Montgomery (born September 16, 1954) is a former American football player in the National Football League for nine years with the Philadelphia Eagles
and Detroit Lions.

 In the past, Montgomery has been the running backs and tight ends coach for St. Louis Rams (1997–2005), the running backs coach for the Detroit Lions
(2006-2007), the running backs coach for the Baltimore Ravens (2008–2013), and the running backs coach for the Cleveland Browns (2014–2015).
</item 18>

<item 19>
Brooklyn Dodgers (NFL)
The Brooklyn Dodgers were an American football team that played in the National Football League from 1930 to 1943, and in 1944 as the Brooklyn Tigers.

 The team played its home games at Ebbets Field of the baseball National League's team, the Brooklyn Dodgers.

 In 1945, because of financial difficulties and the increasing scarcity of major league-level players because of the war-time defense requirements at the height
of World War II, the team was merged with the Boston Yanks and were known as the Yanks for that season.

 This old NFL franchise was not related to the earlier (second incarnation) American Football League II with a franchise that played as the Brooklyn Tigers for
the first half of the 1936 season before moving to Rochester, New York and playing as the Rochester Tigers.

 Another NFL team that played in the Brooklyn borough was the Brooklyn Lions (which became the Brooklyn Horsemen after merging with a team from an earlier first
incarnation AFL of the same name) in 1926.
</item 19>

<item 20>
Don Looney
John Don Looney (September 2, 1916 – April 5, 2015) was a professional American football end in the National Football League.

 He was born in Sulphur Springs, Texas.

 He played three seasons for the Philadelphia Eagles (1940) and the Pittsburgh Steelers (1941–1942).

 He was the first receiver in NFL history to have over 100 yards receiving in each of his first two games, a feat which was not equaled until the 2008 NFL
season by another Eagles wide receiver, DeSean Jackson.

 At the time of his death, Looney was the second oldest living former NFL player.

 He was the father of NFL running back Joe Don Looney, who later died in a one-person motorcycle accident after his NFL career ended.
</item 20>
=== END ITEM id=413a349031417a2c ===

=== ITEM id=b9b83a18c3d600d4 ===
Gold sentences and facts:
Sentence 0: An elevator with a counterbalance approximates an ideal Atwood machine and thereby relieves the driving motor from the load of holding the elevator cab -- it has to overcome only weight difference and inertia of the two masses . The same principle is used for funicular railways with two connected railway cars on inclined tracks , and for the elevators on the Eiffel Tower which counterbalance each other . Ski lifts are another example , where the gondolas move on a closed ( continuous ) pulley system up and down the mountain . The ski lift is similar to the counter-weighted elevator , but with a constraining force provided by the cable in the vertical dimension thereby achieving work in both the horizontal and vertical dimensions . Boat lifts are another type of counter-weighted elevator system approximating an Atwood machine .
  Fact 0.0: An elevator with a counterbalance approximates an ideal Atwood machine.
  Fact 0.1: A counterbalanced elevator relieves the driving motor from the load of holding the elevator cab.
  Fact 0.2: A counterbalanced elevator's driving motor has to overcome only the weight difference and inertia of the two masses.
  Fact 0.3: The same principle is used for funicular railways with two connected railway cars on inclined tracks.
  Fact 0.4: The same principle is used for the elevators on the Eiffel Tower, which counterbalance each other.
  Fact 0.5: Ski lifts are another example.
  Fact 0.6: In ski lifts, the gondolas move on a closed (continuous) pulley system up and down the mountain.
  Fact 0.7: A ski lift is similar to the counter-weighted elevator, but with a constraining force provided by the cable in the vertical dimension.
  Fact 0.8: A ski lift achieves work in both the horizontal and vertical dimensions.
  Fact 0.9: Boat lifts are another type of counter-weighted elevator system approximating an Atwood machine.

Retrieved items:
<item 1>
Atwood machine
) + ( ( I ) \ over ( r ^ ( 2 ) ) ) ) ) ) Tension in string segment nearest m : T 1 = m 1 g ( 2 m 2 + I r 2 ) m 1 + m 2 + I r 2 ( \ displaystyle T_ ( 1 ) = ( (
m_ ( 1 ) g ( 2m_ ( 2 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) ) ) \ over ( m_ ( 1 ) + m_ ( 2 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) ) ) ) Tension in string segment
nearest m : T 2 = m 2 g ( 2 m 1 + I r 2 ) m 1 + m 2 + I r 2 ( \ displaystyle T_ ( 2 ) = ( ( m_ ( 2 ) g ( 2m_ ( 1 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) ) ) \ over (
m_ ( 1 ) + m_ ( 2 ) + ( ( I ) \
</item 1>

<item 2>
Atwood machine
_ ( \ mathrm ( friction ) ) \ over r ) ) \ over ( m_ ( 1 ) + m_ ( 2 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) ) ) ) Tension in string segment nearest m : T 1 = m 1 g (
2 m 2 + I r 2 + τ f r i c t i o n r g ) m 1 + m 2 + I r 2 ( \ displaystyle T_ ( 1 ) = ( ( m_ ( 1 ) g ( 2m_ ( 2 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) + ( ( \ tau _
( \ mathrm ( friction ) ) ) \ over ( rg ) ) ) ) \ over ( m_ ( 1 ) + m_ ( 2 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) ) ) ) Tension in string segment nearest m : T 2 =
m 2 g ( 2 m 1 + I r 2 + τ f r i c t i o n r g ) m 1 + m 2
</item 2>

<item 3>
Atwood machine
+ τ f r i c t i o n r g ) m 1 + m 2 + I r 2 ( \ displaystyle T_ ( 2 ) = ( ( m_ ( 2 ) g ( 2m_ ( 1 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) + ( ( \ tau _ ( \ mathrm (
friction ) ) ) \ over ( rg ) ) ) ) \ over ( m_ ( 1 ) + m_ ( 2 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) ) ) ) Should bearing friction be negligible ( but not the
inertia of the pulley and not the traction of the string on the pulley rim ) , these equations simplify as the following results : Acceleration : a = g ( m 1 −
m 2 ) m 1 + m 2 + I r 2 ( \ displaystyle a = ( ( g ( m_ ( 1 ) - m_ ( 2 ) ) ) \ over ( m_ ( 1 ) + m_ ( 2 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) ) ) )
</item 3>

<item 4>
Atwood machine
Boat lifts are another type of counter-weighted elevator system approximating an Atwood machine . See also ( edit ) Wikimedia Commons has media related to
Atwood 's machine . Frictionless plane Kater 's pendulum Spherical cow Swinging Atwood 's machine Notes ( edit ) Jump up ^ Tipler , Paul A. ( 1991 ) . Physics
For Scientists and Engineers ( 3rd , extended ed . ) . New York : Worth Publishers . p. 160 . ISBN 0 - 87901 - 432 - 6 . Chapter 6 , example 6 - 13 Jump up ^
Goldstein , Herbert ( 1980 ) . Classical Mechanics ( 2nd ed . ) . New Delhi : Addison - Wesley / Narosa Indian Student Edition . pp. 26 -- 27 . ISBN 81 - 85015
- 53 - 8 .
</item 4>

<item 5>
Atwood machine
The angular acceleration of the pulley is given by the no - slip condition : α = a r , ( \ displaystyle \ alpha = ( a \ over r ) , ) where α ( \ displaystyle \
alpha ) is the angular acceleration . The net torque is then : τ n e t = ( T 1 − T 2 ) r − τ f r i c t i o n = I α ( \ displaystyle \ tau _ ( \ mathrm ( net ) )
= \ left ( T_ ( 1 ) - T_ ( 2 ) \ right ) r - \ tau _ ( \ mathrm ( friction ) ) = I \ alpha ) Combining with Newton 's second law for the hanging masses , and
solving for T , T , and a , we get : Acceleration : a = g ( m 1 − m 2 ) − τ f r i c t i o n r m 1 + m 2 + I r 2 ( \ displaystyle a = ( ( g ( m_ ( 1 ) - m_ ( 2 )
) - ( \ tau _ ( \ mathrm ( friction ) ) \ over r ) ) \ over ( m_ (
</item 5>

<item 6>
Atwood machine
( m_ ( 1 ) + m_ ( 2 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) ) ) ) Practical implementations ( edit ) Atwood 's original illustrations show the main pulley 's axle
resting on the rims of another four wheels , to minimize friction forces from the bearings . Many historical implementations of the machine follow this design .
An elevator with a counterbalance approximates an ideal Atwood machine and thereby relieves the driving motor from the load of holding the elevator cab -- it
has to overcome only weight difference and inertia of the two masses . The same principle is used for funicular railways with two connected railway cars on
inclined tracks , and for the elevators on the Eiffel Tower which counterbalance each other . Ski lifts are another example , where the gondolas move on a
closed ( continuous ) pulley system up and down the mountain . The ski lift is similar to the counter-weighted elevator , but with a constraining force provided
by the cable in the vertical dimension thereby achieving work in both the horizontal and vertical dimensions . Boat lifts are another type of counter-weighted
elevator system approximating an Atwood machine .
</item 6>

<item 7>
Atwood machine
ISBN 81 - 85015 - 53 - 8 . Section 1 - 6 , example 2 Jump up ^ See Wikipedia article : https://en.wikipedia.org/wiki/Boat_lift External links ( edit ) Professor
Greenslade 's account on the Atwood Machine Atwood 's Machine by Enrique Zeleny , The Wolfram Demonstrations Project . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Atwood_machine&oldid=792136529 '' Categories : Mechanics Physics experiments Talk Contents About Wikipedia Català
Deutsch Español Français 한국어 Hrvatski Italiano Nederlands 日本 語 Polski Português Русский Srpskohrvatski / српскохрватски Türkçe Українська 中文 Edit links This
page was last edited on 24 July 2017 , at 17 : 58 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
By using this site , you agree to the Terms of Use and Privacy Policy .
</item 7>

<item 8>
Atwood machine
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 8>

<item 9>
Atwood machine
Weight of m 1 ( \ displaystyle m_ ( 1 ) ) and m 2 ( \ displaystyle m_ ( 2 ) ) is simply W 1 = m 1 g ( \ displaystyle W_ ( 1 ) = m_ ( 1 ) g ) and W 2 = m 2 g ( \
displaystyle W_ ( 2 ) = m_ ( 2 ) g ) respectively . Forces affecting m : m 1 g − T = m 1 a ( \ displaystyle \ ; m_ ( 1 ) g-T = m_ ( 1 ) a ) Forces affecting m :
T − m 2 g = m 2 a ( \ displaystyle \ ; T - m_ ( 2 ) g = m_ ( 2 ) a ) and adding the two previous equations we obtain m 1 g − m 2 g = m 1 a + m 2 a ( \
displaystyle \ ; m_ ( 1 ) g - m_ ( 2 ) g = m_ ( 1 ) a + m_ ( 2 ) a ) ,
</item 9>

<item 10>
Atwood machine
Atwood machine - wikipedia Atwood machine Jump to : navigation , search Illustration of Atwood machine , 1905 . The Atwood machine ( or Atwood 's machine ) was
invented in 1784 by the English mathematician George Atwood as a laboratory experiment to verify the mechanical laws of motion with constant acceleration .
Atwood 's machine is a common classroom demonstration used to illustrate principles of classical mechanics . The ideal Atwood Machine consists of two objects of
mass m and m , connected by an inextensible massless string over an ideal massless pulley . When m = m , the machine is in neutral equilibrium regardless of the
position of the weights . When m ≠ m both masses experience uniform acceleration . Contents ( hide ) 1 Equation for constant acceleration 2 Equation for tension
3 Equations for a pulley with inertia and friction 3.1 Practical implementations 4 See also 5 Notes 6 External links Equation for constant acceleration ( edit )
The free body diagrams of the two hanging masses of the Atwood machine .
</item 10>
=== END ITEM id=b9b83a18c3d600d4 ===
