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

=== ITEM id=0ec2d77acbffe17b ===
Gold sentences and facts:
Sentence 0: Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in 1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
  Fact 0.0: Sony Music Entertainment Inc. is sometimes known as Sony Music or by the initials SME.
  Fact 0.1: Sony Music Entertainment Inc. is an American music corporation.
  Fact 0.2: Sony Music Entertainment Inc. is managed and operated by Sony Corporation of America (SCA).
  Fact 0.3: Sony Corporation of America is a subsidiary of Japanese conglomerate Sony Corporation.
  Fact 0.4: In 1929, Sony Music Entertainment was first founded as American Record Corporation (ARC).
  Fact 0.5: In 1938, American Record Corporation was renamed Columbia Recording Corporation.
  Fact 0.6: The 1938 renaming followed ARC's acquisition by CBS.
  Fact 0.7: In 1966, the company was reorganized to become CBS Records.
  Fact 0.8: In 1987, Sony Corporation of Japan bought the company.
  Fact 0.9: In 1991, Sony Corporation of Japan renamed the company SME.
  Fact 0.10: SME is the world's second largest recorded music company, after Universal Music Group.
Sentence 1: Långa nätter is the debut album by singer-songwriter Melissa Horn, released April 30, 2008, on Sony Music Entertainment. It was produced by Lasse Englund and Jan Radesjö. The album features the singles "Långa nätter", "En famn för mig" and "Som jag hade dig förut", a duet with Lars Winnerbäck.
  Fact 1.0: Långa nätter is the debut album by singer-songwriter Melissa Horn.
  Fact 1.1: Långa nätter was released on April 30, 2008.
  Fact 1.2: Långa nätter was released on Sony Music Entertainment.
  Fact 1.3: Långa nätter was produced by Lasse Englund and Jan Radesjö.
  Fact 1.4: The album Långa nätter features the singles 'Långa nätter', 'En famn för mig' and 'Som jag hade dig förut'.
  Fact 1.5: The single 'Som jag hade dig förut' is a duet with Lars Winnerbäck.
Sentence 2: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 2.0: The Right Stuff Records is a reissue record label.
  Fact 2.1: The Right Stuff Records was part of EMI.
  Fact 2.2: EMI is now owned by Universal Music Group.
  Fact 2.3: The Right Stuff Records is based out of Santa Monica, California.
Sentence 3: Santa Monica has a bike action plan and recently launched a Bicycle sharing system in November 2015. The city is traversed by the Marvin Braude Bike Trail. Santa Monica has received the Bicycle Friendly Community Award (Bronze in 2009, Silver in 2013) by the League of American Bicyclists. Local bicycle advocacy organizations include Santa Monica Spoke, a local chapter of the Los Angeles County Bicycle Coalition. Santa Monica is thought to be one of the leaders for bicycle infrastructure and programming in Los Angeles County.[citation needed]
  Fact 3.0: Santa Monica has a bike action plan.
  Fact 3.1: Santa Monica launched a bicycle sharing system in November 2015.
  Fact 3.2: The Marvin Braude Bike Trail traverses Santa Monica.
  Fact 3.3: Santa Monica received the Bicycle Friendly Community Award (Bronze in 2009, Silver in 2013) from the League of American Bicyclists.
  Fact 3.4: Local bicycle advocacy organizations include Santa Monica Spoke.
  Fact 3.5: Santa Monica Spoke is a local chapter of the Los Angeles County Bicycle Coalition.
  Fact 3.6: Santa Monica is thought to be one of the leaders for bicycle infrastructure and programming in Los Angeles County.

Retrieved items:
<item 1>
Sonic Youth Recordings
Sonic Youth Recordings (sometimes referred to as SYR) is a record label established by American alternative rock band Sonic Youth in 1996. SYR was set up to
allow the band to release records by themselves and their friends without the commercial pressures of a major label. As a result, the work on this label tends
towards free improvisation and experimental music.
</item 1>

<item 2>
Sony Music
In 1929, ARC was founded through a merger of several smaller record companies, which, ultimately, transformed into one enterprise known as SME. In the depths of
the Great Depression, the Columbia Phonograph Company (founded in 1888) in the U.S. (including its Okeh Records subsidiary) was acquired by ARC in 1934.
</item 2>

<item 3>
Sony Music
Doug Morris, who was head of Warner Music Group, then Universal Music, became chairman and CEO of the company on July 1, 2011. Sony Music underwent a
restructuring after Morris' arrival. He was joined by L.A. Reid, who became the chairman and CEO of Epic Records. Under Reid, multiple artists from the Jive
half of the former RCA/Jive Label Group moved to Epic. Peter Edge became the new CEO of the RCA Records unit. The RCA Music Group closed down Arista, J Records
and Jive Records in October 2011, with the artists from those labels being moved to RCA Records.
</item 3>

<item 4>
Sony Music
In 2004, SME and Bertelsmann Music Group merged as Sony BMG Music Entertainment. When Sony acquired BMG's half of the conglomerate in 2008, Sony BMG reverted to
the SME name. The buyout led to the dissolution of BMG, which then relaunched as BMG Rights Management. Out of the "Big Three" record companies, with Universal
Music Group being the largest and Warner Music Group, SME is middle-sized.
</item 4>

<item 5>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 5>

<item 6>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 6>

<item 7>
Sony Music
In 1960, Columbia/CBS began negotiations with its main international distributor Philips Records with the goal of CBS starting its own global record company.
Philips' acquisition of Mercury Records in the US in 1961 paved the way for this. CBS only had the rights to the Columbia name in North America; therefore the
international arm founded in 1961 and launched in 1962 utilized the "CBS Records" name only, with Philips Records distributing the label in Europe. CBS's
Mexican record company, Discos Columbia, was renamed Discos CBS by 1963.
</item 7>

<item 8>
Sony Music
Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation
of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in
1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony
Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
</item 8>

<item 9>
Santa Monica, California
Santa Monica has a bike action plan and recently launched a Bicycle sharing system in November 2015. The city is traversed by the Marvin Braude Bike Trail.
Santa Monica has received the Bicycle Friendly Community Award (Bronze in 2009, Silver in 2013) by the League of American Bicyclists. Local bicycle advocacy
organizations include Santa Monica Spoke, a local chapter of the Los Angeles County Bicycle Coalition. Santa Monica is thought to be one of the leaders for
bicycle infrastructure and programming in Los Angeles County.[citation needed]
</item 9>

<item 10>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 10>
=== END ITEM id=0ec2d77acbffe17b ===

=== ITEM id=a92af35dc469191f ===
Gold sentences and facts:
Sentence 0: Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
  Fact 0.0: Some buyers lamented the small size of the first Japanese compacts.
  Fact 0.1: Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810.
  Fact 0.2: The larger cars added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking.
  Fact 0.3: The larger cars added these amenities without increasing the price of the vehicle.
  Fact 0.4: A decade after the 1973 oil crisis, Honda, Toyota and Nissan were affected by the 1981 voluntary export restraints.
  Fact 0.5: A decade after the 1973 oil crisis, Honda, Toyota and Nissan opened US assembly plants.
  Fact 0.6: Honda, Toyota and Nissan established luxury divisions Acura, Lexus and Infiniti, respectively.
  Fact 0.7: Honda, Toyota and Nissan established their luxury divisions to distinguish themselves from their mass-market brands.
Sentence 1: The is a subcompact car produced by Japanese automaker Daihatsu since 2004, and also sold as the . The Passo is sold at "Toyota Corolla Store" Japanese dealerships.
  Fact 1.0: The unnamed subcompact car is produced by Japanese automaker Daihatsu since 2004.
  Fact 1.1: The unnamed subcompact car is also sold under another name that is missing from the sentence.
  Fact 1.2: The Passo is sold at "Toyota Corolla Store" Japanese dealerships.
Sentence 2: The Acura Legend is a mid-size luxury/executive car manufactured by Honda. It was sold in the U.S., Canada, and parts of China under Honda's luxury brand, Acura, from 1985 to 1995, as both a sedan, which was classified as a full-size car, and a coupe, which was classified as a mid-size car (similar to how the Honda Accord is set up today). It was the first flagship sedan sold under the Acura nameplate, until being renamed in 1996 as the Acura 3.5RL. The 3.5RL was the North American version of the KA9 series Honda Legend.
  Fact 2.0: The Acura Legend is a mid-size luxury/executive car manufactured by Honda.
  Fact 2.1: The Acura Legend was sold in the U.S., Canada, and parts of China under Honda's luxury brand, Acura.
  Fact 2.2: The Acura Legend was sold from 1985 to 1995.
  Fact 2.3: The Acura Legend was sold as a sedan, which was classified as a full-size car.
  Fact 2.4: The Acura Legend was sold as a coupe, which was classified as a mid-size car.
  Fact 2.5: The Acura Legend's coupe classification is set up similarly to how the Honda Accord is set up today.
  Fact 2.6: The Acura Legend was the first flagship sedan sold under the Acura nameplate.
  Fact 2.7: The flagship sedan was renamed in 1996 as the Acura 3.5RL.
  Fact 2.8: The Acura 3.5RL was the North American version of the KA9 series Honda Legend.

Retrieved items:
<item 1>
Acura RL
The first-generation Acura RL was a rebadged version of the third-generation Honda Legend, and was first introduced to the North American market in 1996, to
replace the second-generation Acura Legend. The second-generation Acura RL was a rebadged version of the fourth-generation Honda Legend, introduced to the North
American market in September 2004, as a 2005 model. This iteration of the RL received an extensive mid-generational facelift for the 2009 model year, and a
further update for 2011. The third-generation debuted for the 2014 model year as the Acura RLX.
</item 1>

<item 2>
Acura EL
The Acura EL is a subcompact executive car that was built at Honda's Alliston, Ontario, plant, and also the first Acura built in Canada. The EL is a
badge-engineered Honda Civic with a higher level of features.
</item 2>

<item 3>
Janesville Assembly Plant
Janesville Assembly Plant is a former automobile factory owned by General Motors located in Janesville, Wisconsin. Opened in 1919, it was the oldest operating
GM plant when it was largely idled in December 2008, and ceased all remaining production on April 23, 2009. The demolition of the plant began in April 2018.
</item 3>

<item 4>
Ford Motor Company Assembly Plant
The Ford Richmond Plant, formally the Ford Motor Company Assembly Plant, in Richmond, California, was the largest assembly plant to be built on the West Coast
and its conversion to wartime production during World War II aided the United States' war effort. The plant is part of the Rosie the Riveter/World War II Home
Front National Historical Park and is listed on the National Register of Historic Places. It currently houses the National Park Service visitor center, several
private businesses and the Craneway Pavilion, an event venue.
</item 4>

<item 5>
Automotive industry
Rank Group Country Vehicles Toyota Japan 10,213,486 Volkswagen Group Germany 10,126,281 Hyundai South Korea 7,889,538 General Motors United States 7,793,066 5
Ford United States 6,429,485 6 Nissan Japan 5,556,241 7 Honda Japan 4,999,266 8 Fiat Chrysler Automobiles Italy / United States 4,681,457 9 Renault France
3,373,278 10 PSA France 3,152,787 11 Suzuki Japan 2,945,295 12 SAIC China 2,566,793 13 Daimler Germany 2,526,450 14 BMW Germany 2,359,756 15 Changan China
1,715,871
</item 5>

<item 6>
Acura Legend
The Acura Legend is a mid-size luxury/executive car manufactured by Honda. It was sold in the U.S., Canada, and parts of China under Honda's luxury brand,
Acura, from 1985 to 1995, as both a sedan, which was classified as a full-size car, and a coupe, which was classified as a mid-size car (similar to how the
Honda Accord is set up today). It was the first flagship sedan sold under the Acura nameplate, until being renamed in 1996 as the Acura 3.5RL. The 3.5RL was the
North American version of the KA9 series Honda Legend.
</item 6>

<item 7>
Acura RLX
The Acura RLX is a full-size luxury sedan manufactured by Honda and sold under their Acura division, released in 2013. Succeeding the Acura RL, the RLX offers
two versions, a front-wheel drive base model equipped with Acura's Precision All-Wheel Steer (P-AWS) four-wheel steering system, and a hybrid variant featuring
SH-AWD that serves as Acura's flagship. The JDM version, the Honda Legend, is only offered with the SH-AWD powertrain.
</item 7>

<item 8>
1973 oil crisis
Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota
Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM
radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan,
affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to
distinguish themselves from their mass-market brands.
</item 8>

<item 9>
Acura RL
The Acura RL is a mid-sized / executive luxury car that was manufactured by the Acura division of Honda for the 1996–2012 model years over two generations. The
RL was the flagship of the marque, having succeeded the Acura Legend, and was replaced in 2013 by the Acura RLX. All models of the Legend, RL and RLX lines have
been adapted from the Japanese domestic market Honda Legend. The model name "RL" is an abbreviation for "Refined Luxury."
</item 9>

<item 10>
Toyota
By the early 1960s, the US had begun placing stiff import tariffs on certain vehicles. The so - called ``chicken tax ''of 1964 placed a 25% tax on imported
light trucks. In response to the tariff, Toyota, Nissan Motor Co. and Honda Motor Co. began building plants in the US by the early 1980s.
</item 10>
=== END ITEM id=a92af35dc469191f ===

=== ITEM id=b5191fe0ad95f534 ===
Gold sentences and facts:
Sentence 0: Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and with him the rule of the House of Barcelona came to an end.
  Fact 0.0: Martin the Humane was born on 29 July 1356 and died on 31 May 1410.
  Fact 0.1: Martin the Humane was also called the Elder and the Ecclesiastic.
  Fact 0.2: Martin was King of Aragon, Valencia, Sardinia and Corsica.
  Fact 0.3: Martin was Count of Barcelona from 1396.
  Fact 0.4: Martin was King of Sicily from 1409, as Martin II.
  Fact 0.5: Martin failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna.
  Fact 0.6: With Martin's failure, the rule of the House of Barcelona came to an end.
Sentence 1: Urriés is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 59 inhabitants.
  Fact 1.0: Urriés is a municipality located in the province of Zaragoza, Aragon, Spain.
  Fact 1.1: According to the 2004 census (INE), Urriés had a population of 59 inhabitants.
Sentence 2: The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite, built during the 13th and 14th centuries for the kings of Navarre. The Malbork Castle built for the master of the Teutonic order is an example of Brick Gothic architecture. Partial survivals of former royal residences include the Doge's Palace of Venice, the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon, or the famous Conciergerie, former palace of the kings of France, in Paris.
  Fact 2.0: The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite.
  Fact 2.1: The Royal palace of Olite was built during the 13th and 14th centuries for the kings of Navarre.
  Fact 2.2: The Malbork Castle was built for the master of the Teutonic Order.
  Fact 2.3: The Malbork Castle is an example of Brick Gothic architecture.
  Fact 2.4: Partial survivals of former royal residences include the Doge's Palace of Venice.
  Fact 2.5: Partial survivals of former royal residences include the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon.
  Fact 2.6: Partial survivals of former royal residences include the famous Conciergerie, former palace of the kings of France, in Paris.

Retrieved items:
<item 1>
Crown of Aragon
Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism, Greek Orthodoxy Government Feudal monarchy subject to
pacts Monarch 1162 -- 1164 Petronilla (first) 1479 - 1504 1479 -- 1516 Isabella I and Ferdinand II 1700 -- 1716 Charles III (last) Legislature Cortz d'Aragón
Corts Catalanes Corts Valencianes Historical era Middle Ages / Early modern period Union of the Kingdom of Aragon and the County of Barcelona 1162 Conquest of
the Kingdom of Majorca 1231 Conquest of the Kingdom of Valencia 1238 -- 1245 Conquest of the Kingdom of Sardinia 1324 -- 1420 Union of Ferdinand II and Isabella
I 19 October 1469 Conquest of the Kingdom of Naples 1501 -- 1504 Nueva Planta decrees 1716 Area 1443 250,000 km (97,000 sq mi) Preceded by Succeeded by Kingdom
of Aragon County of Barcelona Habsburg Spain Today part of Andorra France Greece Italy Malta Spain Tunisia
</item 1>

<item 2>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
</item 2>

<item 3>
Josep Domènech i Estapà
Catalana de Gas i electricitat building and water tower (1908), the Church of Our Lady of Carmen (Església de la Mare de Déu del Carme) and Carmelite convent
(1910-1921, finished by his son Josep Domènech i Mansana) and Magoria station (1912). He also headed the construction of the Hospital Clínic (1895-1906), based
on a design by Ignasi C. Bartrolí (1881). In the town of Viladrau, he built the Hotel Bofill (1898).
</item 3>

<item 4>
Martin of Aragon
Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of
Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and
with him the rule of the House of Barcelona came to an end.
</item 4>

<item 5>
Palau Güell
The Palau Güell (, ) is a mansion designed by the architect Antoni Gaudí for the industrial tycoon Eusebi Güell and built between 1886 and 1888. It is situated
on the Carrer Nou de la Rambla, in the El Raval neighbourhood of the city of Barcelona in Catalonia, Spain. It is part of the UNESCO World Heritage Site "Works
of Antoni Gaudí".
</item 5>

<item 6>
Urriés
Urriés is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 59
inhabitants.
</item 6>

<item 7>
Gothic architecture
The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite, built during the 13th and 14th centuries for the
kings of Navarre. The Malbork Castle built for the master of the Teutonic order is an example of Brick Gothic architecture. Partial survivals of former royal
residences include the Doge's Palace of Venice, the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon, or the famous
Conciergerie, former palace of the kings of France, in Paris.
</item 7>

<item 8>
Josep Domènech i Estapà
His works in Barcelona include the church of Sant Andreu del Palomar (1881, with Pere Falqués), Teatre Poliorama and Reial Acadèmia de les Ciències (1883),
Palau de la Justícia - Palace of Justice courthouse (1887-1908, with Enric Sagnier i Villavecchia), Palau Montaner, now the Delegación del Gobierno Español
(Delegation of the Spanish Government) in Barcelona (1889-1896, with Lluís Domènech i Montaner), the University of Barcelona's Faculty of Medicine (1904),
Modelo prison (1904, with Salvador Vinyals i Sabaté), the Amparo de Santa Lucía / Empar de Santa Llúcia home for the blind, which eventually became the Museu de
la Ciència de Barcelona, now known as CosmoCaixa Barcelona (1904-1909), the Fabra Observatory (1906), Catalana de Gas i electricitat building and water tower
(1908),
</item 8>

<item 9>
FC Barcelona
After the construction was complete there was no further room for expansion at Les Corts. Back-to-back La Liga titles in 1948 and 1949 and the signing of László
Kubala in June 1950, who would later go on to score 196 goals in 256 matches, drew larger crowds to the games. The club began to make plans for a new stadium.
The building of Camp Nou commenced on 28 March 1954, before a crowd of 60,000 Barça fans. The first stone of the future stadium was laid in place under the
auspices of Governor Felipe Acedo Colunga and with the blessing of Archbishop of Barcelona Gregorio Modrego. Construction took three years and ended on 24
September 1957 with a final cost of 288 million pesetas, 336% over budget.
</item 9>

<item 10>
Museu d'Art Jaume Morera
The Museu d'Art Jaume Morera (Jaume Morera Art Museum) is a museum in Lleida (Catalonia) created by the Diputació de Lleida and the Lleida City Council ("La
Paeria") with the collaboration of the painter Jaume Morera i Galícia. It is the museum of modern and contemporary art of the city of Lleida. Today is
municipally owned and receives financial support from the "Diputació de Lleida" and the Department of Culture of the Generalitat of Catalonia. Its entrance is
free.
</item 10>
=== END ITEM id=b5191fe0ad95f534 ===

=== ITEM id=a27accff6a075427 ===
Gold sentences and facts:
Sentence 0: Kevin Drew (born September 9, 1976) is a Canadian musician and songwriter who, together with Brendan Canning, founded the expansive Toronto baroque-pop collective Broken Social Scene. He was also part of the lesser-known KC Accidental, which consisted of Drew and Charles Spearin, another current member of Broken Social Scene.
  Fact 0.0: Kevin Drew was born September 9, 1976.
  Fact 0.1: Kevin Drew is a Canadian musician and songwriter.
  Fact 0.2: Kevin Drew, together with Brendan Canning, founded the expansive Toronto baroque-pop collective Broken Social Scene.
  Fact 0.3: Kevin Drew was part of the lesser-known KC Accidental.
  Fact 0.4: KC Accidental consisted of Kevin Drew and Charles Spearin.
  Fact 0.5: Charles Spearin is another current member of Broken Social Scene.
Sentence 1: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open air terminal, Gray Line Terminal.
  Fact 1.0: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada.
  Fact 1.1: The Toronto Coach Terminal is located at 610 Bay Street, in the city's Downtown.
  Fact 1.2: The Toronto Coach Terminal is owned by Toronto Coach Terminal Inc.
  Fact 1.3: Toronto Coach Terminal Inc. is a wholly owned subsidiary of the Toronto Transit Commission (TTC).
  Fact 1.4: The TTC managed the station directly until July 8, 2012.
  Fact 1.5: On July 8, 2012, the TTC leased the station in its entirety to bus lines Coach Canada and Greyhound Canada.
  Fact 1.6: The lease to Coach Canada and Greyhound Canada was for $1.2 million annually.
  Fact 1.7: The Toronto Coach Terminal opened in 1931 as the Gray Coach Terminal.
  Fact 1.8: The Art Deco style Gray Coach Terminal was home base for Gray Coach.
  Fact 1.9: Gray Coach was an interurban bus service then owned by the TTC.
  Fact 1.10: The Gray Coach Terminal replaced an earlier open air terminal, Gray Line Terminal.
Sentence 2: Spirit If... is the debut solo album by Broken Social Scene co-founder Kevin Drew. It was released on September 18, 2007. The album is the first in a series entitled "Broken Social Scene Presents:", with each album in the series being a particular member's solo efforts, assisted by fellow Broken Social Scene members. Brendan Canning's album "Something for All of Us", the second in the series, was released in 2008.
  Fact 2.0: Spirit If... is the debut solo album by Broken Social Scene co-founder Kevin Drew.
  Fact 2.1: Spirit If... was released on September 18, 2007.
  Fact 2.2: Spirit If... is the first album in a series entitled 'Broken Social Scene Presents:'.
  Fact 2.3: Each album in the series is a particular member's solo effort, assisted by fellow Broken Social Scene members.
  Fact 2.4: Brendan Canning's album 'Something for All of Us' is the second album in the series.
  Fact 2.5: Brendan Canning's album 'Something for All of Us' was released in 2008.

Retrieved items:
<item 1>
New York City
New York City's public bus fleet is the largest in North America, and the Port Authority Bus Terminal, the main intercity bus terminal of the city, serves 7,000
buses and 200,000 commuters daily, making it the busiest bus station in the world.
</item 1>

<item 2>
Stansted Transit
Stansted Transit Buses Ltd was a bus operating company based in Braintree, with an outstation at Saffron Walden, United Kingdom.
</item 2>

<item 3>
José Antunes Sobrinho
In the original city plan, the interstate buses should also stop at the Central Station. Because of the growth of Brasília (and corresponding growth in the bus
fleet), today the interstate buses leave from the older interstate station (called Rodoferroviária), located at the western end of the Eixo Monumental. The
Central Bus Station also contains a main metro station. A new bus station was opened in July 2010. It is on Saída Sul (South Exit) near Parkshopping Mall and
with its metro station, and it's also an inter-state bus station, used only to leave the Federal District.
</item 3>

<item 4>
Toronto Coach Terminal
The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's
Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station
directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as
the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open
air terminal, Gray Line Terminal.
</item 4>

<item 5>
Teri Byrne
Byrne grew up in Atlanta and spent a lot of time in the stables in which her father raised Arabian horses. She devoted much of her time to speaking out against
cruelty to animals and the inhumane treatment of greyhounds and saddlebred horses. Byrne later graduated from Arizona State University with Honors in
Communication.
</item 5>

<item 6>
PD-4501 Scenicruiser
The GMC PD-4501 Scenicruiser, manufactured by General Motors for The Greyhound Corporation, was a three-axle monocoque two-level coach used by Greyhound from
July 1954 into the mid-70's. 1,001 were made between 1954 and 1956.
</item 6>

<item 7>
America's Got Talent
During seasons one through six (2006 -- 11), the live shows were filmed at Stage 36 of CBS Television City in Los Angeles. In season seven (2012), the live
shows were held at the New Jersey Performing Arts Center in Newark. From seasons eight through ten (2013 -- 15), live performances were held at Radio City Music
Hall in New York. From season eleven (2016) onwards the live shows are being held at the Dolby Theatre.
</item 7>

<item 8>
Montclair-Boonton Line
Trains along the Montclair-Boonton Line heading eastward usually originate at Hackettstown, Mount Olive, Lake Hopatcong, Dover, or Montclair State University,
bound for either Hoboken Terminal or New York Penn Station.
</item 8>

<item 9>
Philadelphia
Philadelphia is also a major hub for Greyhound Lines, which operates 24-hour service to points east of the Mississippi River. Most of Greyhound's services in
Philadelphia operate to/from the Philadelphia Greyhound Terminal, located at 1001 Filbert Street in Center City Philadelphia. In 2006, the Philadelphia
Greyhound Terminal was the second busiest Greyhound terminal in the United States, after the Port Authority Bus Terminal in New York. Besides Greyhound, six
other bus operators provide service to the Center City Greyhound terminal: Bieber Tourways, Capitol Trailways, Martz Trailways, Peter Pan Bus Lines, Susquehanna
Trailways, and the bus division for New Jersey Transit. Other services include Megabus and Bolt Bus.
</item 9>

<item 10>
Spirit If...
Spirit If... is the debut solo album by Broken Social Scene co-founder Kevin Drew. It was released on September 18, 2007. The album is the first in a series
entitled "Broken Social Scene Presents:", with each album in the series being a particular member's solo efforts, assisted by fellow Broken Social Scene
members. Brendan Canning's album "Something for All of Us", the second in the series, was released in 2008.
</item 10>
=== END ITEM id=a27accff6a075427 ===
