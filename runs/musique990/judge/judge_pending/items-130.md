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

=== ITEM id=07670039dc458395 ===
Gold sentences and facts:
Sentence 0: Universal owned the rights to the "Oswald the Lucky Rabbit" character, although Walt Disney and Ub Iwerks had created Oswald, and their films had enjoyed a successful theatrical run. After Charles Mintz had unsuccessfully demanded that Disney accept a lower fee for producing the property, Mintz produced the films with his own group of animators. Instead, Disney and Iwerks created Mickey Mouse who in 1928 stared in the first "sync" sound animated short, Steamboat Willie. This moment effectively launched Walt Disney Studios' foothold, while Universal became a minor player in film animation. Universal subsequently severed its link to Mintz and formed its own in-house animation studio to produce Oswald cartoons headed by Walter Lantz.
  Fact 0.0: Universal owned the rights to the "Oswald the Lucky Rabbit" character.
  Fact 0.1: Walt Disney and Ub Iwerks had created Oswald the Lucky Rabbit.
  Fact 0.2: Disney and Iwerks' Oswald films had enjoyed a successful theatrical run.
  Fact 0.3: Charles Mintz unsuccessfully demanded that Disney accept a lower fee for producing the Oswald property.
  Fact 0.4: Mintz produced the Oswald films with his own group of animators.
  Fact 0.5: Disney and Iwerks created Mickey Mouse.
  Fact 0.6: Mickey Mouse starred in 1928 in the first "sync" sound animated short, Steamboat Willie.
  Fact 0.7: Steamboat Willie effectively launched Walt Disney Studios' foothold.
  Fact 0.8: Universal became a minor player in film animation.
  Fact 0.9: Universal severed its link to Mintz.
  Fact 0.10: Universal formed its own in-house animation studio to produce Oswald cartoons.
  Fact 0.11: Universal's in-house animation studio was headed by Walter Lantz.
Sentence 1: The Mickey Mouse Club is an American variety television show that aired intermittently from 1955 to 1996 and returned in 2017 to social media. Created by Walt Disney and produced by Walt Disney Productions, the program was first televised in 1955 by ABC, featuring a regular but ever - changing cast of mostly teen performers. ABC broadcast reruns weekday afternoons during the 1958 -- 1959 season, airing right after American Bandstand. The show was revived after its initial 1955 -- 1959 run on ABC, first from 1977 -- 1979 for first - run syndication, again from 1989 -- 1996 as The All - New Mickey Mouse Club (also known to fans as MMC from 1993 -- 1996) airing exclusively on cable television's The Disney Channel, then rebooted in 2017 with the moniker Club Mickey Mouse airing exclusively on internet social media.
  Fact 1.0: The Mickey Mouse Club is an American variety television show.
  Fact 1.1: The Mickey Mouse Club aired intermittently from 1955 to 1996.
  Fact 1.2: The Mickey Mouse Club returned in 2017 to social media.
  Fact 1.3: The Mickey Mouse Club was created by Walt Disney and produced by Walt Disney Productions.
  Fact 1.4: The Mickey Mouse Club was first televised in 1955 by ABC.
  Fact 1.5: The Mickey Mouse Club featured a regular but ever-changing cast of mostly teen performers.
  Fact 1.6: ABC broadcast reruns of The Mickey Mouse Club on weekday afternoons during the 1958-1959 season.
  Fact 1.7: The ABC reruns aired right after American Bandstand.
  Fact 1.8: The Mickey Mouse Club was revived for first-run syndication from 1977 to 1979.
  Fact 1.9: The Mickey Mouse Club was revived again from 1989 to 1996 as The All-New Mickey Mouse Club, also known to fans as MMC from 1993 to 1996.
  Fact 1.10: The All-New Mickey Mouse Club aired exclusively on cable television's The Disney Channel.
  Fact 1.11: The Mickey Mouse Club was rebooted in 2017 with the moniker Club Mickey Mouse.
  Fact 1.12: Club Mickey Mouse airs exclusively on internet social media.

Retrieved items:
<item 1>
Building a Building
Building a Building is a 1933 American animated short film produced by Walt Disney Production and released by United Artists. A remake of the 1928 Oswald the
Lucky Rabbit film "Sky Scrappers", the cartoon depicts Mickey Mouse working at a construction site under the supervision of Peg-Leg Pete while Minnie Mouse is
selling box lunches to the workers. It was directed by David Hand, his first directorial assignment at Disney, and features the voices of Walt Disney as Mickey,
Marcellite Garner as Minnie, and Billy Bletcher as Pete.
</item 1>

<item 2>
Universal Pictures
Universal owned the rights to the "Oswald the Lucky Rabbit" character, although Walt Disney and Ub Iwerks had created Oswald, and their films had enjoyed a
successful theatrical run. After Charles Mintz had unsuccessfully demanded that Disney accept a lower fee for producing the property, Mintz produced the films
with his own group of animators. Instead, Disney and Iwerks created Mickey Mouse who in 1928 stared in the first "sync" sound animated short, Steamboat Willie.
This moment effectively launched Walt Disney Studios' foothold, while Universal became a minor player in film animation. Universal subsequently severed its link
to Mintz and formed its own in-house animation studio to produce Oswald cartoons headed by Walter Lantz.
</item 2>

<item 3>
Mickey Mouse
Mickey first appeared in the short Plane Crazy, debuting publicly in the short film Steamboat Willie (1928), one of the first sound cartoons. He went on to
appear in over 130 films, including The Band Concert (1935), Brave Little Tailor (1938), and Fantasia (1940). Mickey appeared primarily in short films, but also
occasionally in feature - length films. Ten of Mickey's cartoons were nominated for the Academy Award for Best Animated Short Film, one of which, Lend a Paw,
won the award in 1942. In 1978, Mickey became the first cartoon character to have a star on the Hollywood Walk of Fame.
</item 3>

<item 4>
Mickey's Revue
Mickey's Revue is a 1932 Walt Disney cartoon, directed by Wilfred Jackson, which features Mickey Mouse, Minnie Mouse, Horace Horsecollar and Clarabelle Cow
performing a song and dance show.
</item 4>

<item 5>
Mickey Mouse
Mickey Mouse First appearance Steamboat Willie November 18, 1928 Created by Walt Disney Ub Iwerks Voiced by Walt Disney (1928 -- 1966) Carl W. Stalling (1929)
Clarence Nash (1934) Jimmy MacDonald (1947 -- 1977) Wayne Allwine (1977 -- 2009) Les Perkins (1986 -- 1987) Bret Iwan (2009 -- present) Chris Diamantopoulos
(2013 -- present) (see voice actors) Developed by Floyd Gottfredson Les Clark Fred Moore Information Full name Michael Mouse Aliases Bob Cratchit King Mickey
Mickey (Wizards of Mickey) Species Mouse Gender Male Occupation Detective (MM Mickey Mouse Mystery Magazine) Family Mickey Mouse family Significant other (s)
Minnie Mouse Pet dog Pluto
</item 5>

<item 6>
Mickey Mouse
Mickey Mouse is a funny animal cartoon character and the mascot of The Walt Disney Company. He was created by Walt Disney and Ub Iwerks at the Walt Disney
Studios in 1928. An anthropomorphic mouse who typically wears red shorts, large yellow shoes, and white gloves, Mickey is one of the world's most recognizable
characters.
</item 6>

<item 7>
Mickey Mouse
This claim, however, has been debunked by Disney historian Jim Korkis, since at the time of Mickey Mouse's development, Disney Studios had been located on
Hyperion Avenue for several years, and Walt Disney never kept an office or other working space at Warner Brothers, having no professional relationship with
Warner Brothers, as the Alice Comedies and Oswald cartoons were distributed by Universal.
</item 7>

<item 8>
Walt Disney anthology television series
The original version of the series premiered on ABC on Wednesday, October 27, 1954. The show was broadcast weekly on one of the Big Three television networks
until 1990, a 36 - year span with only a two - year hiatus from 1984 until 1985. The series was broadcast on Sunday for 25 of those years. From 1991 until 1997,
the series aired infrequently.
</item 8>

<item 9>
Mickey Mouse
In the spring of 1928, Disney asked Ub Iwerks to start drawing up new character ideas. Iwerks tried sketches of various animals, such as dogs and cats, but none
of these appealed to Disney. A female cow and male horse were also rejected. They would later turn up as Clarabelle Cow and Horace Horsecollar. A male frog was
also rejected. It would later show up in Iwerks' own Flip the Frog series. Walt Disney got the inspiration for Mickey Mouse from a tame mouse at his desk at
Laugh - O - Gram Studio in Kansas City, Missouri. In 1925, Hugh Harman drew some sketches of mice around a photograph of Walt Disney. These inspired Ub Iwerks
to create a new mouse character for Disney. ``Mortimer Mouse ''had been Disney's original name for the character before his wife, Lillian, convinced him to
change it, and ultimately Mickey Mouse came to be. The actor Mickey Rooney claimed that, during his Mickey McGuire days, he met cartoonist Walt Disney at the
Warner Brothers studio, and that Disney was inspired to name Mickey Mouse after him.
</item 9>

<item 10>
The Mickey Mouse Club
The Mickey Mouse Club is an American variety television show that aired intermittently from 1955 to 1996 and returned in 2017 to social media. Created by Walt
Disney and produced by Walt Disney Productions, the program was first televised in 1955 by ABC, featuring a regular but ever - changing cast of mostly teen
performers. ABC broadcast reruns weekday afternoons during the 1958 -- 1959 season, airing right after American Bandstand. The show was revived after its
initial 1955 -- 1959 run on ABC, first from 1977 -- 1979 for first - run syndication, again from 1989 -- 1996 as The All - New Mickey Mouse Club (also known to
fans as MMC from 1993 -- 1996) airing exclusively on cable television's The Disney Channel, then rebooted in 2017 with the moniker Club Mickey Mouse airing
exclusively on internet social media.
</item 10>
=== END ITEM id=07670039dc458395 ===

=== ITEM id=0641c2140fcf8c4f ===
Gold sentences and facts:
Sentence 0: Navardún is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 54 inhabitants.
  Fact 0.0: Navardún is a municipality located in the province of Zaragoza.
  Fact 0.1: Navardún is located in Aragon, Spain.
  Fact 0.2: According to the 2004 census (INE), the Navardún municipality has a population of 54 inhabitants.
Sentence 1: The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite, built during the 13th and 14th centuries for the kings of Navarre. The Malbork Castle built for the master of the Teutonic order is an example of Brick Gothic architecture. Partial survivals of former royal residences include the Doge's Palace of Venice, the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon, or the famous Conciergerie, former palace of the kings of France, in Paris.
  Fact 1.0: The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite.
  Fact 1.1: The Palais des Papes and the Royal palace of Olite were built during the 13th and 14th centuries for the kings of Navarre.
  Fact 1.2: The Malbork Castle was built for the master of the Teutonic order.
  Fact 1.3: The Malbork Castle is an example of Brick Gothic architecture.
  Fact 1.4: Partial survivals of former royal residences include the Doge's Palace of Venice.
  Fact 1.5: Partial survivals of former royal residences include the Palau de la Generalitat in Barcelona.
  Fact 1.6: The Palau de la Generalitat was built in the 15th century for the kings of Aragon.
  Fact 1.7: Partial survivals of former royal residences include the famous Conciergerie, former palace of the kings of France, in Paris.
Sentence 2: Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and with him the rule of the House of Barcelona came to an end.
  Fact 2.0: Martin the Humane (29 July 1356 – 31 May 1410) was also called the Elder and the Ecclesiastic.
  Fact 2.1: Martin the Humane was King of Aragon, Valencia, Sardinia and Corsica.
  Fact 2.2: Martin the Humane was Count of Barcelona from 1396.
  Fact 2.3: Martin the Humane was King of Sicily from 1409 as Martin II.
  Fact 2.4: Martin the Humane failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna.
  Fact 2.5: The failure to secure Frederic's accession ended the rule of the House of Barcelona.

Retrieved items:
<item 1>
FC Barcelona
After the construction was complete there was no further room for expansion at Les Corts. Back-to-back La Liga titles in 1948 and 1949 and the signing of László
Kubala in June 1950, who would later go on to score 196 goals in 256 matches, drew larger crowds to the games. The club began to make plans for a new stadium.
The building of Camp Nou commenced on 28 March 1954, before a crowd of 60,000 Barça fans. The first stone of the future stadium was laid in place under the
auspices of Governor Felipe Acedo Colunga and with the blessing of Archbishop of Barcelona Gregorio Modrego. Construction took three years and ended on 24
September 1957 with a final cost of 288 million pesetas, 336% over budget.
</item 1>

<item 2>
Martin of Aragon
Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of
Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and
with him the rule of the House of Barcelona came to an end.
</item 2>

<item 3>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
</item 3>

<item 4>
Gothic architecture
The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite, built during the 13th and 14th centuries for the
kings of Navarre. The Malbork Castle built for the master of the Teutonic order is an example of Brick Gothic architecture. Partial survivals of former royal
residences include the Doge's Palace of Venice, the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon, or the famous
Conciergerie, former palace of the kings of France, in Paris.
</item 4>

<item 5>
Reconquista
Ferdinand and Isabella completed the Reconquista with a war against the Emirate of Granada that started in 1482 and ended with Granada's surrender on January 2,
1492. The Moors in Castile previously numbered ``half a million within the realm. ''By 1492 some 100,000 had died or been enslaved, 200,000 had emigrated, and
200,000 remained in Castile. Many of the Muslim elite, including Granada's former Emir Muhammad XII, who had been given the area of the Alpujarras mountains as
a principality, found life under Christian rule intolerable and emigrated to Tlemcen in North Africa.
</item 5>

<item 6>
Berdejo
Berdejo is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 66
inhabitants.
</item 6>

<item 7>
Piedratajada
Piedratajada (Piedratallada or Pietallada), is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the
municipality has a population of 168 inhabitants.
</item 7>

<item 8>
Barizo
Barizo is a fishing town in the northern part of Spain, specifically along the Costa da Morte in the province of A Coruña in the autonomous region of Galicia.
</item 8>

<item 9>
Josep Domènech i Estapà
Catalana de Gas i electricitat building and water tower (1908), the Church of Our Lady of Carmen (Església de la Mare de Déu del Carme) and Carmelite convent
(1910-1921, finished by his son Josep Domènech i Mansana) and Magoria station (1912). He also headed the construction of the Hospital Clínic (1895-1906), based
on a design by Ignasi C. Bartrolí (1881). In the town of Viladrau, he built the Hotel Bofill (1898).
</item 9>

<item 10>
Casa de los Pinelo
The Casa de los Pinelo is a Renaissance building located in the centre of Seville in Spain. It houses both the Real Academia Sevillana de Buenas Letras and the
Real Academia de Bellas Artes de Santa Isabel de Hungría.
</item 10>

<item 11>
Potes
Potes is a municipality in the autonomous community of Cantabria in Spain. It is the capital of the Comarca of Liébana and is located in the centre of it. It is
bordered to the north by Cillorigo de Liébana, to the west by Camaleño, to the south by Vega de Liébana and to the east by Cabezón de Liébana.
</item 11>

<item 12>
José Enrique Varela
José Enrique Varela Iglesias, 1st Marquis of San Fernando de Varela (April 17, 1891 – March 24, 1951) was a Spanish military officer noted for his role as a
Nationalist commander in the Spanish Civil War.
</item 12>

<item 13>
Jaulín
Jaulín is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 307
inhabitants.
</item 13>

<item 14>
Valencia
Valencia has experienced a surge in its cultural development during the last thirty years, exemplified by exhibitions and performances at such iconic
institutions as the Palau de la Música, the Palacio de Congresos, the Metro, the City of Arts and Sciences (Ciutat de les Arts i les Ciències), the Valencian
Museum of Enlightenment and Modernity (Museo Valenciano de la Ilustracion y la Modernidad), and the Institute of Modern Art (Instituto Valenciano de Arte
Moderno). The various productions of Santiago Calatrava, a renowned structural engineer, architect, and sculptor and of the architect Félix Candela have
contributed to Valencia's international reputation. These public works and the ongoing rehabilitation of the Old City (Ciutat Vella) have helped improve the
city's livability and tourism is continually increasing.
</item 14>

<item 15>
Castiliscar
Castiliscar is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 395
inhabitants.
</item 15>

<item 16>
Aleran
Aleran was the Count of Barcelona from 848 to 852. He was also Count of Empúries and Roussillon and Margrave of Septimania together with Isembart from 849 or
850 to 852.
</item 16>

<item 17>
Urriés
Urriés is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 59
inhabitants.
</item 17>

<item 18>
Valencia
World-renowned (and city-born) architect Santiago Calatrava produced the futuristic City of Arts and Sciences (Ciutat de les Arts i les Ciències), which
contains an opera house/performing arts centre, a science museum, an IMAX cinema/planetarium, an oceanographic park and other structures such as a long covered
walkway and restaurants. Calatrava is also responsible for the bridge named after him in the centre of the city. The Music Palace (Palau De La Música) is
another noteworthy example of modern architecture in Valencia.
</item 18>

<item 19>
Cuevas de San Clemente
Cuevas de San Clemente is a municipality located in the province of Burgos, Castile and León, Spain. According to the 2004 census (INE), the municipality has a
population of 59 inhabitants.
</item 19>

<item 20>
Cuevas del Drach
The Caves of Drach (modern Catalan spelling: Coves del Drac [ˈkɔβəz ðəl ˈdɾak]; Spanish: Cuevas del Drach; lit. "Dragon caves") are four great caves that are
located in the island of Majorca, Balearic Islands, Spain, extending to a depth of 25 m and reaching approximately 4 km in length. They are in the municipality
of Manacor, near the locality of Porto Cristo. They were first mentioned in a letter dated 1338. The four caves, called Black Cave, White Cave, Cave of Luis
Salvador, and Cave of the French, are connected to each other.
</item 20>

<item 21>
Layana
Layana is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 120
inhabitants.
</item 21>

<item 22>
Navacerrada Dam
Navacerrada Dam is a reservoir at Navacerrada in the Community of Madrid, Spain. At an elevation of 1200 m, its maximum surface area is .
</item 22>

<item 23>
Monastery of la Murta
The Monastery of Santa Maria de la Murta is a former monastery of the order of the Hieronymites located in the Valley of La Murta in Alzira (Valencia), Spain.
</item 23>

<item 24>
Carreño
Carreño is a municipality in the autonomous community of the Principality of Asturias, Spain. It is bordered by Corvera de Asturias on the west, Gozón on the
north, the Cantabrian Sea on the north and east, and Gijón on the east and south. Its capital is Candás.
</item 24>

<item 25>
Rebellion of the Alpujarras (1499–1501)
The Rebellion of the Alpujarras (1499–1501) was a series of uprisings by the Muslim population of the Kingdom of Granada, Crown of Castile (formerly, the
Emirate of Granada) against their Catholic rulers. They began in 1499 in the city of Granada in response to mass forced conversion of the Muslim population to
the Catholic faith, which were perceived as violations of the 1491 Treaty of Granada. The uprising in the city quickly died down, but it was followed by more
serious revolts in the nearby mountainous area of the Alpujarras. The Catholic forces, on some occasions led personally by King Ferdinand, succeeded in
suppressing the revolts and inflicted severe punishment on the Muslim population.
</item 25>

<item 26>
Santa Marta de Magasca
Santa Marta de Magasca is a municipality located in the province of Cáceres, Extremadura, Spain. According to the 2006 census (INE), the municipality has a
population of 252 inhabitants.
</item 26>

<item 27>
Galicia (Spain)
In the 3rd century it was made a province, under the name Gallaecia, which included also northern Portugal, Asturias, and a large section of what today is known
as Castile and León.
</item 27>

<item 28>
Battle of Alto de los Godos
The Battle of Alto de los Godos was a battle that took place on 25 May 1813 in Maturín, Venezuela, in the Spanish colonial Viceroyalty of New Granada. It
resulted in a patriot victory against the forces of Spanish general Domingo de Monteverde.
</item 28>

<item 29>
Valencia
The city remained in the hands of Christian troops until 1102, when the Almoravids retook the city and restored the Muslim religion. Although the self-styled
'Emperor of All Spain', Alfonso VI of León and Castile, drove them from the city, he was not strong enough to hold it. The Christians set it afire before
abandoning it, and the Almoravid Masdali took possession on 5 May 1109. The event was commemorated in a poem by Ibn Khafaja in which he thanked Yusuf ibn
Tashfin for the city's liberation.The declining power of the Almoravids coincided with the rise of a new dynasty in North Africa, the Almohads, who seized
control of the peninsula from the year 1145, although their entry into Valencia was deterred by Ibn Mardanis, King of Valencia and Murcia until 1171, at which
time the city finally fell to the North Africans. The two Muslim dynasties would rule Valencia for more than a century.
</item 29>

<item 30>
Universitat (Barcelona Metro)
Universitat is a Barcelona Metro station named after Plaça de la Universitat, split between Eixample and Ciutat Vella districts of Barcelona, where the station
is located in. This square holds the historical building of Universitat de Barcelona, celebrated for its neo-gothic style. The station is accessible for
disabled persons since 1995, when Barcelona Metro line 2 opened its platforms. It is served by TMB-operated Barcelona Metro lines L1 and L2.
</item 30>

<item 31>
Polideportivo Huerta del Rey
Polideportivo Huerta del Rey is an arena located in Valladolid, Spain. It is primarily used for team handball and is the home arena of BM Atlético Valladolid
and BM Aula Cultural. From 1976 to 1985 it was the home of CB Valladolid in basketball, before moving to the Pabellón Polideportivo Pisuerga which is used by
the handball team for European matches. The arena holds 3,500 people.
</item 31>

<item 32>
Museu d'Art Jaume Morera
The Museu d'Art Jaume Morera (Jaume Morera Art Museum) is a museum in Lleida (Catalonia) created by the Diputació de Lleida and the Lleida City Council ("La
Paeria") with the collaboration of the painter Jaume Morera i Galícia. It is the museum of modern and contemporary art of the city of Lleida. Today is
municipally owned and receives financial support from the "Diputació de Lleida" and the Department of Culture of the Generalitat of Catalonia. Its entrance is
free.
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
Bordalba
Bordalba is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 92
inhabitants.
</item 34>

<item 35>
Sobrado, A Pobra de Trives
Sobrado (San Salvador) is a parish in A Pobra de Trives municipality, Ourense province, Galicia region of north-west Spain. It lies towards the north-east of
the province.
</item 35>

<item 36>
Guijo de Santa Bárbara
Guijo de Santa Bárbara is a municipality located in the province of Cáceres, Extremadura, Spain. According to the 2005 census (INE), the municipality has a
population of 429 inhabitants.
</item 36>

<item 37>
Navardún
Navardún is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 54
inhabitants.
</item 37>

<item 38>
Art Annex
The Art Annex is a historic building on the campus of the University of New Mexico in Albuquerque, New Mexico. Built in 1926, it originally served as the
university's library. The building was designed by Trost & Trost and Elson H. Norris and features a Mayan-influenced hybrid form of Pueblo Revival architecture.
It was listed in the New Mexico State Register of Cultural Properties in 1975 and the National Register of Historic Places in 1988.
</item 38>

<item 39>
Crown of Aragon
Crown of Aragon Corona d'Aragón (Aragonese) Corona d'Aragó (Catalan) Corona Aragonum (Latin) Corona de Aragón (Spanish) Aragoiko koroa (Basque) Composite
monarchy, confederation of kingdoms, or individual polities ruled by one king 1162 -- 1716 Standard Coat of arms Territories subject to the Crown of Aragon in
1441 Capital see Capital below Languages Official languages: Aragonese, Catalan, Latin Minority languages: Occitan, Sardinian, Corsican, Neapolitan, Sicilian,
Castilian, Basque, Greek, Maltese, Andalusian Arabic, Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism,
</item 39>

<item 40>
Drassanes (Barcelona Metro)
Drassanes is a Barcelona Metro station located underneath "Portal de la Santa Madrona", just off "La Rambla" in the Ciutat Vella district of Barcelona. It is
named after the nearby "Drassanes Reials de Barcelona", the old shipyards that are now the home of the "Museu Marítim de Barcelona". It is the closest station
to the Port of Barcelona and one of the network's closest stations to the sea, and is served by TMB-operated Barcelona Metro line L3.
</item 40>

<item 41>
Catalan language
Catalan (/ˈkætəlæn/; autonym: català [kətəˈla] or [kataˈla]) is a Romance language named for its origins in Catalonia, in what is northeastern Spain and
adjoining parts of France. It is the national and only official language of Andorra, and a co-official language of the Spanish autonomous communities of
Catalonia, the Balearic Islands, and Valencia (where the language is known as Valencian, and there exist regional standards). It also has semi-official status
in the city of Alghero on the Italian island of Sardinia. It is also spoken with no official recognition in parts of the Spanish autonomous communities of
Aragon (La Franja) and Murcia (Carche), and in the historic French region of Roussillon/Northern Catalonia, roughly equivalent to the department of
Pyrénées-Orientales.
</item 41>

<item 42>
Palau Güell
The Palau Güell (, ) is a mansion designed by the architect Antoni Gaudí for the industrial tycoon Eusebi Güell and built between 1886 and 1888. It is situated
on the Carrer Nou de la Rambla, in the El Raval neighbourhood of the city of Barcelona in Catalonia, Spain. It is part of the UNESCO World Heritage Site "Works
of Antoni Gaudí".
</item 42>

<item 43>
Alejandro Llorente y Lannas
Alejandro Llorente y Lannas (Cádiz, Spain, 1814 – Madrid, Spain, 30 December 1901) was a Spanish politician, writer, journalist and historian who served as
Minister of State in 1864, in a cabinet headed by Ramón María Narváez, 1st Duke of Valencia. He was a Knight of the Golden Fleece and Knight Grand Cross of the
Order of Charles III.
</item 43>

<item 44>
Sant Martí d'Empúries
Sant Martí d'Empúries is an entity of the town of L'Escala. It is located next to the ruins of Empúries or Empòrion. Ancient Greeks established the settlement
in the 6th century BC. It was the county seat until 1079 Empúries moved to Castelló d'Empúries place less exposed to attack.
</item 44>

<item 45>
Assut de l'Or Bridge
The Assut de l'Or Bridge (Valencian: "Pont de l'Assut de l'Or", Spanish: "Puente de la Presa del Oro") is a white single-pylon cable-stayed bridge in Valencia,
Spain designed by Valencian architect and civil engineer Santiago Calatrava and completed in December 2008. The name "l'Assut de l'Or" is Valencian for "the Dam
of the Gold" and refers to a dam that was located nearby, although locally it is referred to as "El Jamonero" (The Ham Holder) or "Pont de l'Arpa", Spanish:
"Puente del Arpa" (The Harp Bridge). Calatrava called it the Serreria Bridge.
</item 45>

<item 46>
Treaty of Barcelona (1493)
The Treaty of Barcelona was signed on 19 January 1493 between France and the Crown of Aragon. Based on the terms of the agreement, France returned Roussillon
and Cerdagne to the Crown of Aragon. In return, the Crown of Aragon vowed to maintain neutrality during any French invasions of Italy.
</item 46>

<item 47>
Crown of Aragon
Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism, Greek Orthodoxy Government Feudal monarchy subject to
pacts Monarch 1162 -- 1164 Petronilla (first) 1479 - 1504 1479 -- 1516 Isabella I and Ferdinand II 1700 -- 1716 Charles III (last) Legislature Cortz d'Aragón
Corts Catalanes Corts Valencianes Historical era Middle Ages / Early modern period Union of the Kingdom of Aragon and the County of Barcelona 1162 Conquest of
the Kingdom of Majorca 1231 Conquest of the Kingdom of Valencia 1238 -- 1245 Conquest of the Kingdom of Sardinia 1324 -- 1420 Union of Ferdinand II and Isabella
I 19 October 1469 Conquest of the Kingdom of Naples 1501 -- 1504 Nueva Planta decrees 1716 Area 1443 250,000 km (97,000 sq mi) Preceded by Succeeded by Kingdom
of Aragon County of Barcelona Habsburg Spain Today part of Andorra France Greece Italy Malta Spain Tunisia
</item 47>

<item 48>
Valencia
The third largest city in Spain and the 24th most populous municipality in the European Union, Valencia has a population of 809,267 within its administrative
limits on a land area of 134.6 km2 (52 sq mi). The urban area of Valencia extending beyond the administrative city limits has a population of between 1,561,000
and 1,564,145. 1,705,742 or 2,300,000 or 2,516,818 people live in the Valencia metropolitan area. Between 2007 and 2008 there was a 14% increase in the foreign
born population with the largest numeric increases by country being from Bolivia, Romania and Italy.
</item 48>

<item 49>
Monastery of Aguas Vivas
The Monastery of Santa María de Aguas Vivas, located in the municipality of Carcaixent (Valencia), Spain, is a religious building dating back to the 13th
century.
</item 49>

<item 50>
Valencia
The city went through serious troubles in the mid-fourteenth century. On the one hand were the decimation of the population by the Black Death of 1348 and
subsequent years of epidemics — and on the other, the series of wars and riots that followed. Among these were the War of the Union, a citizen revolt against
the excesses of the monarchy, led by Valencia as the capital of the kingdom — and the war with Castile, which forced the hurried raising of a new wall to resist
Castilian attacks in 1363 and 1364. In these years the coexistence of the three communities that occupied the city—Christian, Jewish and Muslim — was quite
contentious. The Jews who occupied the area around the waterfront had progressed economically and socially, and their quarter gradually expanded its boundaries
at the expense of neighbouring parishes. Meanwhile, Muslims who remained in the city after the conquest were entrenched in a Moorish neighbourhood next to the
present-day market Mosen Sorel. In 1391 an uncontrolled mob attacked the Jewish quarter, causing its virtual disappearance and leading to the forced conversion
of its surviving members to Christianity. The Muslim quarter was attacked during a similar tumult among the populace in 1456, but the consequences were minor.
</item 50>
=== END ITEM id=0641c2140fcf8c4f ===

=== ITEM id=ac27c6c1351380e0 ===
Gold sentences and facts:
Sentence 0: Brooklyn College is a public college in Brooklyn, New York City. It is part of the City University of New York.
  Fact 0.0: Brooklyn College is a public college in Brooklyn, New York City.
  Fact 0.1: Brooklyn College is part of the City University of New York.
Sentence 1: Ernest Glenn McClain (August 6, 1918 Massillon, Ohio - April 25, 2014 Washington, DC) was professor emeritus of music at Brooklyn College. McClain is known for his efforts to establish the ancient mathematical discipline of music as the means to unlock the deepest meaning of history's great religious and philosophical texts. His writings offer a musical-mathematical explanation of crucial passages in texts of world literature, including the Bible, the Rig Veda, the Egyptian Book of the Dead, and Plato. All of these passages deal with numbers that he claimed had either been ignored or misinterpreted throughout the centuries. McClain's explanation is based on the meanings of these numbers within the context of the quadrivium, the four ancient mathematical disciplines of arithmetic, music, geometry and astronomy. His discovery of identical or similar numbers and parallel mathematical constructs in Sumer, Egypt, Babylon, Palestine and Greece, suggests the historical continuity of a common spiritual tradition linking the microcosm of the soul to the macrocosm of the universe. His work provides much of the missing mathematical detail for what scholars often call the Music of the Spheres.
  Fact 1.0: Ernest Glenn McClain was born August 6, 1918 in Massillon, Ohio.
  Fact 1.1: Ernest Glenn McClain died April 25, 2014 in Washington, DC.
  Fact 1.2: Ernest Glenn McClain was professor emeritus of music at Brooklyn College.
  Fact 1.3: Ernest Glenn McClain is known for his efforts to establish the ancient mathematical discipline of music as the means to unlock the deepest meaning of history's great religious and philosophical texts.
  Fact 1.4: McClain's writings offer a musical-mathematical explanation of crucial passages in texts of world literature.
  Fact 1.5: The texts of world literature include the Bible, the Rig Veda, the Egyptian Book of the Dead, and Plato.
  Fact 1.6: All of these passages deal with numbers that McClain claimed had either been ignored or misinterpreted throughout the centuries.
  Fact 1.7: McClain's explanation is based on the meanings of these numbers within the context of the quadrivium.
  Fact 1.8: The quadrivium is the four ancient mathematical disciplines of arithmetic, music, geometry and astronomy.
  Fact 1.9: McClain discovered identical or similar numbers and parallel mathematical constructs in Sumer, Egypt, Babylon, Palestine and Greece.
  Fact 1.10: McClain's discovery suggests the historical continuity of a common spiritual tradition linking the microcosm of the soul to the macrocosm of the universe.
  Fact 1.11: McClain's work provides much of the missing mathematical detail for what scholars often call the Music of the Spheres.

Retrieved items:
<item 1>
Jonathan Alder High School
Jonathan Alder High School is an NCA accredited public high school located in Plain City, Ohio. It is the only high school in the Jonathan Alder Local School
District. The school, as well as the district, are named after Jonathan Alder, the first white settler in Madison County.
</item 1>

<item 2>
Service High School
Robert Service High School is a public high school in Anchorage, Alaska. It had an enrollment of 1,779 students as of August 2, 2016. Serving grades 9 through
12, the school was named for the poet Robert W. Service. Part of the Anchorage School District, the school opened in 1971 and was the last of four high schools
built by the district (its lineal predecessor, the Anchorage Independent School District) within a decade. Service High originally operated as Service-Hanshew;
as was the case common within Anchorage during that time, junior and senior high schools shared a single building. Included in the case with other junior-senior
high schools in Anchorage, a separate structure was built to educate the junior student body and referred as Hanshew Middle School in the period of the 1980s
oil glut. This is located approximately two miles west of Service along the Lake Otis Parkway. The school completed a partial renovation in 2005. The official
school colors are green and gold, and its mascot is the cougar. Service High School's current principal is Frank Hauser.
</item 2>

<item 3>
Jack Clay
A graduate of the Northwestern University school of speech under Alvina Krause, Clay taught at Oberlin College (1956 - 1957), the University of Miami (1957 -
1961), and the University of South Florida (1961 - 1966). He also headed the Professional Actors Training Programs at Southern Methodist University (1966 -
1986) and the University of Washington (1986 - 1991.) While in Dallas, He founded "Stage #1," a professional acting company, and served as its artistic director
for eight years.
</item 3>

<item 4>
Graph query row:
organization: Brooklyn College
part_of: City University of New York
</item 4>

<item 5>
Vern McGrew
McGrew undertook post-graduate study at the University of Texas and later the University of Texas Law School. He signed up for military service from 1954 to
1956. He did not take part in athletics in his later life and instead used his studies to gain a placement at Humble Oil, at which he spent 30 years of his
working life. He retired in the 1980s and lived until the age of 82. He died at Methodist Hospital in Houston.
</item 5>

<item 6>
Ernest G. McClain
Ernest Glenn McClain (August 6, 1918 Massillon, Ohio - April 25, 2014 Washington, DC) was professor emeritus of music at Brooklyn College. McClain is known for
his efforts to establish the ancient mathematical discipline of music as the means to unlock the deepest meaning of history's great religious and philosophical
texts. His writings offer a musical-mathematical explanation of crucial passages in texts of world literature, including the Bible, the Rig Veda, the Egyptian
Book of the Dead, and Plato. All of these passages deal with numbers that he claimed had either been ignored or misinterpreted throughout the centuries.
McClain's explanation is based on the meanings of these numbers within the context of the quadrivium, the four ancient mathematical disciplines of arithmetic,
music, geometry and astronomy. His discovery of identical or similar numbers and parallel mathematical constructs in Sumer, Egypt, Babylon, Palestine and
Greece, suggests the historical continuity of a common spiritual tradition linking the microcosm of the soul to the macrocosm of the universe. His work provides
much of the missing mathematical detail for what scholars often call the Music of the Spheres.
</item 6>

<item 7>
Ashland Community High School
Ashland Community High School was located in Ashland, Maine, USA. It was part of Maine School Administrative District 32, or MSAD 32, which serves Ashland,
Garfield Plantation, Masardis, Oxbow, Portage Lake and Sheridan, Maine. There was a student population of 200 in school grades 7–12, with eighteen faculty
members as well as administrators, a counselor and three support personnel. The school had achieved accredited status with the New England Association of
Schools and Colleges.
</item 7>

<item 8>
Pelham High School (Georgia)
Pelham High School is a public high school located in Pelham, Georgia, United States. The school serves grades 9-12 in the Pelham City School District.
</item 8>

<item 9>
Emmanuel Christian Seminary
Emmanuel Christian Seminary (formerly Emmanuel School of Religion) is the graduate theological seminary of Milligan College. The school is located near Johnson
City, Tennessee, United States in Elizabethton, Tennessee city limits and in the community of Milligan. The seminary was founded in 1965 as an freestanding
institution, though closely related to Milligan College, but became one of the graduate schools of the college in July 2015. It was founded by church leaders
and scholars within the Christian churches and churches of Christ and the Christian Church (Disciples of Christ) who recognized the need for a seminary rooted
in the heritage of the Stone-Campbell wing of the Reformed tradition while still engaging in theological preparation for ministers. The seminary's campus is
located on a hill overlooking the Appalachian Mountains of northeast Tennessee.
</item 9>

<item 10>
McNary High School
McNary High School is a public high school located in Keizer, Oregon, United States. It is named for Charles L. McNary, a U.S. Senator who was from the Keizer
area.
</item 10>
=== END ITEM id=ac27c6c1351380e0 ===

=== ITEM id=b216ff303bc051a7 ===
Gold sentences and facts:
Sentence 0: The Sazerac is a local New Orleans variation of a cognac or whiskey cocktail, named for the "Sazerac de Forge et Fils" brand of cognac brandy that served as its original main ingredient. The drink is most traditionally a combination of
  Fact 0.0: The Sazerac is a local New Orleans variation of a cognac or whiskey cocktail.
  Fact 0.1: The Sazerac is named for the 'Sazerac de Forge et Fils' brand of cognac brandy.
  Fact 0.2: The 'Sazerac de Forge et Fils' brand of cognac brandy served as the Sazerac's original main ingredient.
  Fact 0.3: The drink is most traditionally a combination of
Sentence 1: The fleur - de-lis is used by a number of sports teams, especially when it echoes a local flag. This is true with the former Quebec Nordiques National Hockey League team and the former Montreal Expos Major League Baseball team, the Serie A team Fiorentina, the Bundesliga side SV Darmstadt 98 (also known as Die Lilien -- The Lilies), the Major League Soccer team the Montreal Impact, the sports teams of New Orleans, Louisiana in the NFL, NBA and the Pacific Coast League, the Rugby League team Wakefield Trinity Wildcats and the NPSL team Detroit City FC. Marc - André Fleury, a Canadian ice hockey goaltender, has a fleur - de-lis logo on his mask. The UFC Welterweight Champion from 2006 to 2013, Georges St - Pierre, has a tattoo of the fleur - de-lis on his right calf. The IT University of Copenhagen's soccer team ITU F.C. has it in their logo. France used the symbol in the official emblem on the 2019 FIFA Women's World Cup
  Fact 1.0: The fleur-de-lis is used by a number of sports teams, especially when it echoes a local flag.
  Fact 1.1: The former Quebec Nordiques National Hockey League team used the fleur-de-lis.
  Fact 1.2: The former Montreal Expos Major League Baseball team used the fleur-de-lis.
  Fact 1.3: The Serie A team Fiorentina uses the fleur-de-lis.
  Fact 1.4: The Bundesliga side SV Darmstadt 98 (also known as Die Lilien -- The Lilies) uses the fleur-de-lis.
  Fact 1.5: The Major League Soccer team the Montreal Impact uses the fleur-de-lis.
  Fact 1.6: The sports teams of New Orleans, Louisiana in the NFL, NBA and the Pacific Coast League use the fleur-de-lis.
  Fact 1.7: The Rugby League team Wakefield Trinity Wildcats uses the fleur-de-lis.
  Fact 1.8: The NPSL team Detroit City FC uses the fleur-de-lis.
  Fact 1.9: Marc-André Fleury, a Canadian ice hockey goaltender, has a fleur-de-lis logo on his mask.
  Fact 1.10: Georges St-Pierre was the UFC Welterweight Champion from 2006 to 2013.
  Fact 1.11: Georges St-Pierre has a tattoo of the fleur-de-lis on his right calf.
  Fact 1.12: The IT University of Copenhagen's soccer team ITU F.C. has the fleur-de-lis in their logo.
  Fact 1.13: France used the fleur-de-lis symbol in the official emblem on the 2019 FIFA Women's World Cup.
Sentence 2: McAfee's Benchmark is a brand of Kentucky Straight Bourbon Whiskey produced by the Sazerac Company at its Buffalo Trace Distillery in Frankfort, Kentucky. The full name of the brand that appears on the bottle is "McAfee's Benchmark Old No. 8 Brand" (with "Benchmark" rendered in much larger letters than the rest). The primary brand expression is an 80 U.S. proof (40% alcohol by volume) bourbon aged "at least 36 months" according to its label.
  Fact 2.0: McAfee's Benchmark is a brand of Kentucky Straight Bourbon Whiskey.
  Fact 2.1: McAfee's Benchmark is produced by the Sazerac Company at its Buffalo Trace Distillery in Frankfort, Kentucky.
  Fact 2.2: The full name of the McAfee's Benchmark brand on the bottle is 'McAfee's Benchmark Old No. 8 Brand'.
  Fact 2.3: 'Benchmark' is rendered in much larger letters than the rest of the name on the bottle.
  Fact 2.4: The primary McAfee's Benchmark brand expression is an 80 U.S. proof (40% alcohol by volume) bourbon.
  Fact 2.5: The primary McAfee's Benchmark brand expression is aged 'at least 36 months' according to its label.

Retrieved items:
<item 1>
Abraham & Straus
BULLET::::- 1900's - Federated Department Stores, Inc. was formed in 1900 as a holding company by several family-owned department stores, including Abraham &
Straus, F&R Lazarus & Co. (along with its Cincinnati-based subsidiary, Shillito's), and Filene's of Boston. Corporate offices established in Columbus, Ohio,
later moved to Cincinnati. In 1992, Federated Department Stores merges with Allied Stores Corporation. The A&S and Jordan Marsh divisions were consolidated,
forming the A&S/Jordan Marsh division, headquartered in Brooklyn, NY. Early in the new year, Macy's files for bankruptcy protection under Chapter 11. In 1994
the Federated Department Stores acquired the now bankrupt R.H. Macy & Company and combines Macy's, headquartered in New York City, with A&S/Jordan Marsh. In
1995, the name Abraham & Straus is dropped in favor of the more widely known name Macy's, and Macy's East is formed. Other A&S locations were converted to
Stern's.
</item 1>

<item 2>
New Orleans Saints
The New Orleans Saints are a professional American football team based in New Orleans, Louisiana. The Saints currently compete in the National Football League
(NFL) as a member of the league's National Football Conference (NFC) South division. The team was founded by John W. Mecom Jr., David Dixon and the city of New
Orleans. The Saints began play in Tulane Stadium in 1967.
</item 2>

<item 3>
Cork (city)
Cork City is at the heart of industry in the south of Ireland. Its main area of industry is pharmaceuticals, with Pfizer Inc. and Swiss company Novartis being
big employers in the region. The most famous product of the Cork pharmaceutical industry is Viagra. Cork is also the European headquarters of Apple Inc. where
over 3,000 staff are involved in manufacturing, R&D and customer support. Logitech and EMC Corporation are also important IT employers in the area. Three
hospitals are also among the top ten employers in the city (see table below).
</item 3>

<item 4>
Sazerac
The Sazerac is a local New Orleans variation of a cognac or whiskey cocktail, named for the "Sazerac de Forge et Fils" brand of cognac brandy that served as its
original main ingredient. The drink is most traditionally a combination of
</item 4>

<item 5>
Fleur-de-lis
The fleur - de-lis is used by a number of sports teams, especially when it echoes a local flag. This is true with the former Quebec Nordiques National Hockey
League team and the former Montreal Expos Major League Baseball team, the Serie A team Fiorentina, the Bundesliga side SV Darmstadt 98 (also known as Die Lilien
-- The Lilies), the Major League Soccer team the Montreal Impact, the sports teams of New Orleans, Louisiana in the NFL, NBA and the Pacific Coast League, the
Rugby League team Wakefield Trinity Wildcats and the NPSL team Detroit City FC. Marc - André Fleury, a Canadian ice hockey goaltender, has a fleur - de-lis logo
on his mask. The UFC Welterweight Champion from 2006 to 2013, Georges St - Pierre, has a tattoo of the fleur - de-lis on his right calf. The IT University of
Copenhagen's soccer team ITU F.C. has it in their logo. France used the symbol in the official emblem on the 2019 FIFA Women's World Cup
</item 5>

<item 6>
Cathedral of Saint Mary of the Immaculate Conception (Lafayette, Indiana)
The Cathedral of Saint Mary of the Immaculate Conception is the cathedral of the Roman Catholic Diocese of Lafayette in Indiana. It is located at 1207 Columbia
Street in Lafayette, Indiana. It is also a contributing property in the St. Mary Historic District.
</item 6>

<item 7>
Mosaic
In the following century Ravenna, the capital of the Western Roman Empire, became the center of late Roman mosaic art (see details in Ravenna section). Milan
also served as the capital of the western empire in the 4th century. In the St Aquilinus Chapel of the Basilica of San Lorenzo, mosaics executed in the late 4th
and early 5th centuries depict Christ with the Apostles and the Abduction of Elijah; these mosaics are outstanding for their bright colors, naturalism and
adherence to the classical canons of order and proportion. The surviving apse mosaic of the Basilica of Sant'Ambrogio, which shows Christ enthroned between
Saint Gervasius and Saint Protasius and angels before a golden background date back to the 5th and to the 8th century, although it was restored many times
later. The baptistery of the basilica, which was demolished in the 15th century, had a vault covered with gold-leaf tesserae, large quantities of which were
found when the site was excavated.
</item 7>

<item 8>
McAfee
On January 4, 2006, the Securities and Exchange Commission filed suit against McAfee for overstating its 1998–2000 net revenue by US$622,000,000. Without
admitting any wrongdoing, McAfee simultaneously settled the complaint, and agreed to pay a $50 million penalty and rework its accounting practices. The fine was
for accounting fraud; known as channel stuffing that served to inflate their revenue to their investors.
</item 8>

<item 9>
USS Sea Devil (SSN-664)
USS "Sea Devil" (SSN-664), a "Sturgeon"-class attack submarine, was the second ship of the United States Navy to be named for the sea devil ("Manta birostria"),
also known as the manta ray or devil ray, the largest of all living rays, noted for power and endurance.
</item 9>

<item 10>
Super Bowl
Super Bowl The generic Super Bowl logo used since Super Bowl XLV in 2011, showcasing the Vince Lombardi Trophy. First played January 15, 1967; 51 years ago
(1967 - 01 - 15) Trophy Vince Lombardi Trophy Recent and upcoming games 2017 season Super Bowl LII U.S. Bank Stadium (February 4, 2018) 2018 season Super Bowl
LIII Mercedes - Benz Stadium (February 3, 2019)
</item 10>

<item 11>
Martin Marietta
The Martin Marietta Corporation was an American company founded in 1961 through the merger of Glenn L. Martin Company and American Marietta Corporation. The
combined company became a leader in chemicals, aerospace, and electronics. In 1995, it merged with Lockheed Corporation to form Lockheed Martin.
</item 11>

<item 12>
Milan, New Orleans
Milan is a neighborhood of the city of New Orleans, Louisiana, U.S.A. A sub-district of the Central City/Garden District Area, its boundaries as defined by the
City Planning Commission are: South Claiborne Avenue to the north, Toledano Street and Louisiana Avenue to the east, St. Charles Avenue to the south, and
Napoleon Avenue to the west.
</item 12>

<item 13>
Gender symbol
The two standard sex symbols are the Mars symbol ♂ (often considered to represent a shield and spear) for male and Venus symbol ♀ (often considered to represent
a bronze mirror with a handle) for female, derived from astrological symbols, denoting the classical planets Mars and Venus, respectively. They were first used
to denote the effective sex of plants (i.e. sex of individual in a given crossbreed, since most plants are hermaphroditic) by Carl Linnaeus in 1751.
</item 13>

<item 14>
Mount Macelwane
Mount Macelwane () is the highest peak in the eastern part of the Nash Hills of Antarctica. The peak was positioned by the U.S. Ellsworth–Byrd Traverse Party on
December 14, 1958, and named for Reverend James B. Macelwane, S.J., first chairman of the Technical Panel for Seismology and Gravity of the U.S. National
Committee for the International Geophysical Year, as set up by the National Academy of Sciences. It lies within the Chilean Antarctic Territory.
</item 14>

<item 15>
ASME Medal
The ASME Medal, created in 1920, is the highest award bestowed by the ASME (founded as the American Society of Mechanical Engineers) Board of Governors for
"eminently distinguished engineering achievement". The award has been presented every year since 1996 (first medalist was awarded in 1921), and it consists of a
$15,000 honorarium, a certificate, a travel supplement not to exceed $750, and a gold medal inscribed with the words, "What is not yet, may be".
</item 15>

<item 16>
Richmond, Virginia
The Greater Richmond area was named the third-best city for business by MarketWatch in September 2007, ranking behind only the Minneapolis and Denver areas and
just above Boston. The area is home to six Fortune 500 companies: electric utility Dominion Resources; CarMax; Owens & Minor; Genworth Financial; MeadWestvaco;
McKesson Medical-Surgical and Altria Group. However, only Dominion Resources and MeadWestvaco are headquartered within the city of Richmond; the others are
located in the neighboring counties of Henrico and Hanover. In 2008, Altria moved its corporate HQ from New York City to Henrico County, adding another Fortune
500 corporation to Richmond's list. In February 2006, MeadWestvaco announced that they would move from Stamford, Connecticut, to Richmond in 2008 with the help
of the Greater Richmond Partnership, a regional economic development organization that also helped locate Aditya Birla Minacs, Amazon.com, and Honeywell
International, to the region.
</item 16>

<item 17>
3M
The 3M Company, formerly known as the Minnesota Mining and Manufacturing Company is an American multinational conglomerate corporation operating in the fields
of industry, worker safety, health care, and consumer goods. The company produces a variety of products, including adhesives, abrasives, laminates, passive fire
protection, personal protective equipment, window films, paint protection films, dental and orthodontic products, electrical & electronic connecting and
insulating materials, medical products, car-care products, electronic circuits, healthcare software and optical films. It is based in Maplewood, Minnesota, a
suburb of St. Paul.
</item 17>

<item 18>
Red
Surveys show that red is the color most associated with courage. In western countries red is a symbol of martyrs and sacrifice, particularly because of its
association with blood. Beginning in the Middle Ages, the Pope and Cardinals of the Roman Catholic Church wore red to symbolize the blood of Christ and the
Christian martyrs. The banner of the Christian soldiers in the First Crusade was a red cross on a white field, the St. George's Cross. According to Christian
tradition, Saint George was a Roman soldier who was a member of the guards of the Emperor Diocletian, who refused to renounce his Christian faith and was
martyred. The Saint George's Cross became the Flag of England in the 16th century, and now is part of the Union Flag of the United Kingdom, as well as the Flag
of the Republic of Georgia.
</item 18>

<item 19>
Billiken
Today, the Billiken is the official mascot of Saint Louis University and St. Louis University High School, both Jesuit institutions located in St. Louis. The
Billiken is also the official mascot of the Royal Order of Jesters, an invitation only Shriner group, affiliated with Freemasonry. The Billiken also became the
namesake of Billiken Shokai, the Japanese toy & model manufacturing company (established 1976).
</item 19>

<item 20>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 20>

<item 21>
Sant'Eustachio
Sant'Eustachio is a Roman Catholic titular church and minor basilica in Rome, named for the martyr Saint Eustace. It is located on Via di Sant'Eustachio in the
rione Sant'Eustachio, a block west of the Pantheon and via della Rotonda, and a block east of Sant'Ivo alla Sapienza and the Via della Dogana Vecchia.
</item 21>

<item 22>
Dell
Dell service and support brands include the Dell Solution Station (extended domestic support services, previously "Dell on Call"), Dell Support Center (extended
support services abroad), Dell Business Support (a commercial service-contract that provides an industry-certified technician with a lower call-volume than in
normal queues), Dell Everdream Desktop Management ("Software as a Service" remote-desktop management, originally a SaaS company founded by Elon Musk's cousin,
Lyndon Rive, which Dell bought in 2007), and Your Tech Team (a support-queue available to home users who purchased their systems either through Dell's website
or through Dell phone-centers).
</item 22>

<item 23>
University of Miami
University of Miami Latin: Universitas Miamiensis Motto Magna est veritas (Latin) Motto in English Great is the truth Type Private Established 1925; 93 years
ago (1925) Academic affiliations NAICU SURA ORAU Endowment $949 million (2017) Budget $3.3 billion (2016) Chairman Richard D. Fain President Julio Frenk Provost
Jeffrey Duerk Academic staff 3,045 Administrative staff 10,985 Students 16,801 Undergraduates 10,849 Postgraduates 5,952 Location Coral Gables, Florida, U.S.
Campus Suburban Total 453 acres (1.83 km) Colors Orange, Green, White Nickname Hurricanes Sporting affiliations NCAA Division I -- ACC Mascot Sebastian the Ibis
Website www.miami.edu
</item 23>

<item 24>
Tucson, Arizona
On Sentinel Peak (also known as "'A' Mountain"), just west of downtown, there is a giant "A" in honor of the University of Arizona. Starting in about 1916, a
yearly tradition developed for freshmen to whitewash the "A", which was visible for miles. However, at the beginning of the Iraq War, anti-war activists painted
it black. This was followed by a paint scuffle where the "A" was painted various colors until the city council intervened. It is now red, white and blue except
when it is white or another color decided by a biennial election. Because of the three-color paint scheme often used, the shape of the A can be vague and
indistinguishable from the rest of the peak. The top of Sentinel Peak, which is accessible by road, offers an outstanding scenic view of the city looking
eastward. A parking lot located near the summit of Sentinel Peak was formerly a popular place to watch sunsets or view the city lights at night.
</item 24>

<item 25>
Mechtilde of the Blessed Sacrament
Mechtilde of the Blessed Sacrament (birth name Catherine de Bar, 31 December 1614 – 6 April 1698), was born at Saint-Dié, Lorraine in northeastern France.
</item 25>

<item 26>
Cardinal (Catholic Church)
It is because of the scarlet color of cardinals' vesture that the bird of the same name has become known as such.[citation needed]
</item 26>

<item 27>
Mount McCallum
Mount McCallum () is a peak rising to about immediately northwest of the Mount Marwick, in the Explorers Range of the Bowers Mountains in Antarctica. Following
a proposal by M.G. Laird, leader of a New Zealand Antarctic Research Programme geological party to the area, 1981–82, the mountain was named after New Zealand
scientist and mountaineer G. McCallum, who worked in Antarctica in the 1963–64 season, and who perished in an avalanche on Mount Ruapehu, New Zealand, in 1981.
</item 27>

<item 28>
McCauley Mountain (Pennsylvania)
McCauley Mountain (also known as McAuley Mountain or McCauley's Mountain) is a mountain in Columbia County, Pennsylvania, in the United States. Its official
elevation is above sea level. The mountain is a synclinal mountain. Main rock formations on and near it include the Mauch Chunk Formation and the Pottsville
Formation. There are also coal deposits on it. The coal deposits were discovered in 1826 and mining of them began in the 1850s. However, coal mining on the east
side of the mountain proved to be a commercial failure. There are a number of ponds on the mountain, some of which were created during the mining. However,
others are natural vernal pools. Some of the ponds are surrounded by hemlocks and deciduous trees. Major streams near the mountain include Scotch Run, Beaver
Run, and Catawissa Creek. The mountain is named after Alexander McCauley, who settled there in 1774.
</item 28>

<item 29>
McLean Glacier
McLean Glacier () is a tributary glacier located north of Mount Hemphill in the southwest part of the Anare Mountains, Antarctica, draining west and entering
the lower part of Ebbe Glacier just south of Beaman Glacier. It was named by the Advisory Committee on Antarctic Names for Kenneth S. McLean, a topographic
engineer with the United States Geological Survey Topo East–West party that surveyed this area in the 1962–63 season.
</item 29>

<item 30>
Mosaic
In the small shrine of San Vittore in ciel d'oro, now a chapel of Sant'Ambrogio, every surface is covered with mosaics from the second half of the 5th century.
Saint Victor is depicted in the center of the golden dome, while figures of saints are shown on the walls before a blue background. The low spandrels give space
for the symbols of the four Evangelists.
</item 30>

<item 31>
Small Cowper Madonna
In 2015 the National Gallery of Art loaned the "Small Cowper Madonna" to the Worcester Art Museum in Massachusetts (U.S.) to be exhibited alongside "The Virgin
and Child (The Northbrook Madonna)". The Northbrook Madonna is in the Worcester Art Museum's permanent collection and was once attributed to Raphael. One hope
of the exhibition was to identify the Master of the Northbrook Madonna.
</item 31>

<item 32>
Santa Monica, California
Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the
area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two
different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast
day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were
reminiscent of the tears that Saint Monica shed over her son's early impiety.
</item 32>

<item 33>
Blanton's
Blanton's is a brand of bourbon whiskey produced and marketed by the Sazerac Company. It is distilled in Frankfort, Kentucky at the Buffalo Trace Distillery.
</item 33>

<item 34>
Martyrs' Shrine
The Martyrs' Shrine is a Roman Catholic church in Midland, Ontario, Canada, which is consecrated to the memory of the Canadian Martyrs, six Jesuit Martyrs and
two lay persons from the mission of Sainte-Marie among the Hurons. It is one of nine national shrines in Canada, including, among others, St. Joseph's Oratory
in Montreal and the Basilica of Sainte-Anne-de-Beaupré.
</item 34>

<item 35>
University of Notre Dame
It also operates facilities in Chicago and Cincinnati for its executive MBA program. Additionally, the Alliance for Catholic Education program offers a Master
of Education program where students study at the university during the summer and teach in Catholic elementary schools, middle schools, and high schools across
the Southern United States for two school years.
</item 35>

<item 36>
Malden Catholic High School
Malden Catholic High School is a private, Catholic secondary school located in Malden, Massachusetts. The school was founded by the Congregation of the Brothers
of St. Francis Xavier, an international congregation of religious brothers. It is a member of the Xaverian Brothers Sponsored Schools and the National Catholic
Educational Association.
</item 36>

<item 37>
Gillette Stadium
Gillette Stadium is a stadium located in Foxborough, Massachusetts, 28 miles (45 km) southwest of downtown Boston and 20 miles (32 km) northeast of downtown
Providence, Rhode Island. It serves as the home stadium and administrative offices for both the NFL's New England Patriots football franchise and MLS's New
England Revolution soccer team. In 2012, it also became the home stadium for the football program of the University of Massachusetts (UMass), while on - campus
Warren McGuirk Alumni Stadium was undergoing renovations. Gillette will continue to host higher attended home games.
</item 37>

<item 38>
Chris Klaus
Christopher W. Klaus (born 1973 in Sarasota, Florida) is an American technology entrepreneur. He was founder and CTO of Internet Security Systems (ISS), a
company which he started in the early 1990s, and then sold to IBM in 2006 for $1.3B. As of 2016, he is the CEO of Kaneva, a game company which he founded in
2004, and also the main financier for multiple business accelerators in the Atlanta area.
</item 38>

<item 39>
Valencia
On 9 July 2006, during Mass at Valencia's Cathedral, Our Lady of the Forsaken Basilica, Pope Benedict XVI used, at the World Day of Families, the Santo Caliz, a
1st-century Middle-Eastern artifact that some Catholics believe is the Holy Grail. It was supposedly brought to that church by Emperor Valerian in the 3rd
century, after having been brought by St. Peter to Rome from Jerusalem. The Santo Caliz (Holy Chalice) is a simple, small stone cup. Its base was added in
Medieval Times and consists of fine gold, alabaster and gem stones.
</item 39>

<item 40>
Made in USA
The Made in USA mark is a country of origin label indicating the product is ``all or virtually all ''made in the United States. The label is regulated by the
Federal Trade Commission (FTC).
</item 40>

<item 41>
Paris
Montmartre gained its name from the martyrdom of Saint Denis, first bishop of Paris, atop the Mons Martyrum, "Martyr's mound", in 250.
</item 41>

<item 42>
San Pietro in Ciel d'Oro
San Pietro in Ciel d'Oro (Italian for "Saint Peter in Golden Sky") is a Roman Catholic basilica (and a former cathedral) of the Augustinians in Pavia, Italy, in
the Lombardy region. Its name refers to the mosaics of gold leaf behind glass tesserae that decorates the ceiling of the apse. The plain exterior is of brick,
with sandstone quoins and window framing. The paving of the church floor is now lower than the modern street level of Piazza San Pietro in Ciel d'Oro, which
lies before its façade.
</item 42>

<item 43>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 43>

<item 44>
McAfee's Benchmark
McAfee's Benchmark is a brand of Kentucky Straight Bourbon Whiskey produced by the Sazerac Company at its Buffalo Trace Distillery in Frankfort, Kentucky. The
full name of the brand that appears on the bottle is "McAfee's Benchmark Old No. 8 Brand" (with "Benchmark" rendered in much larger letters than the rest). The
primary brand expression is an 80 U.S. proof (40% alcohol by volume) bourbon aged "at least 36 months" according to its label.
</item 44>

<item 45>
Delta DMD
Delta DMD (), a subsidiary company of Delta Holding, is an importer and wholesaler of food and beauty products with headquarters in Belgrade, Serbia. It is also
operating in neighboring Montenegro. It was founded in 1997, and has around 340 employees.
</item 45>

<item 46>
Mosaic Dallas
Mosaic Dallas, formerly Fidelity Union Life Insurance Building, is a residential development in the City Center District of downtown Dallas, Texas (USA),
adjacent to Thanks-giving Square. The complex is located at 300 North Akard Street, across the street from DART's Akard Station, which serves its , and light
rail lines.
</item 46>

<item 47>
The Saint in New York (film)
The Saint in New York is an American 1938 crime film, directed by Ben Holmes and adapted from Leslie Charteris's novel of the same name by Charles Kaufman and
Mortimer Offner. After a police lieutenant is killed, the New York Police Department enlists gentleman criminal Simon Templar to fight criminal elements in the
city.
</item 47>

<item 48>
Warsaw
The mermaid (syrenka) is Warsaw's symbol and can be found on statues throughout the city and on the city's coat of arms. This imagery has been in use since at
least the mid-14th century. The oldest existing armed seal of Warsaw is from the year 1390, consisting of a round seal bordered with the Latin inscription
Sigilium Civitatis Varsoviensis (Seal of the city of Warsaw). City records as far back as 1609 document the use of a crude form of a sea monster with a female
upper body and holding a sword in its claws. In 1653 the poet Zygmunt Laukowski asks the question:
</item 48>

<item 49>
Anthony Maria Zaccaria
Saint Anthony Maria Zaccaria (Italian: Antonio Maria Zaccaria) (1502 – 5 July 1539) was an early leader of the Counter Reformation, the founder of religious
orders (Barnabites) and a promoter of the devotion to the Passion of Christ, the Eucharist and the renewal of the religious life among the lay people. His feast
day is celebrated on 5 July.
</item 49>

<item 50>
Holy Name Cathedral (Steubenville, Ohio)
Holy Name Cathedral is a Catholic cathedral in Steubenville, Ohio, United States. It is the seat of the Diocese of Steubenville.
</item 50>
=== END ITEM id=b216ff303bc051a7 ===
