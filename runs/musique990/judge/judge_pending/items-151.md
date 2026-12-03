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

=== ITEM id=c5d7240745801020 ===
Gold sentences and facts:
Sentence 0: Europeans came to the Delaware Valley in the early 17th century, with the first settlements founded by the Dutch, who in 1623 built Fort Nassau on the Delaware River opposite the Schuylkill River in what is now Brooklawn, New Jersey. The Dutch considered the entire Delaware River valley to be part of their New Netherland colony. In 1638, Swedish settlers led by renegade Dutch established the colony of New Sweden at Fort Christina (present day Wilmington, Delaware) and quickly spread out in the valley. In 1644, New Sweden supported the Susquehannocks in their military defeat of the English colony of Maryland. In 1648, the Dutch built Fort Beversreede on the west bank of the Delaware, south of the Schuylkill near the present-day Eastwick section of Philadelphia, to reassert their dominion over the area. The Swedes responded by building Fort Nya Korsholm, named New Korsholm after a town that is now in Finland. In 1655, a Dutch military campaign led by New Netherland Director-General Peter Stuyvesant took control of the Swedish colony, ending its claim to independence, although the Swedish and Finnish settlers continued to have their own militia, religion, and court, and to enjoy substantial autonomy under the Dutch. The English conquered the New Netherland colony in 1664, but the situation did not really change until 1682, when the area was included in William Penn's charter for Pennsylvania.
  Fact 0.0: Europeans came to the Delaware Valley in the early 17th century.
  Fact 0.1: The first settlements in the Delaware Valley were founded by the Dutch.
  Fact 0.2: In 1623, the Dutch built Fort Nassau on the Delaware River opposite the Schuylkill River.
  Fact 0.3: Fort Nassau was in what is now Brooklawn, New Jersey.
  Fact 0.4: The Dutch considered the entire Delaware River valley to be part of their New Netherland colony.
  Fact 0.5: In 1638, Swedish settlers led by renegade Dutch established the colony of New Sweden at Fort Christina.
  Fact 0.6: Fort Christina is present-day Wilmington, Delaware.
  Fact 0.7: The Swedish settlers quickly spread out in the valley.
  Fact 0.8: In 1644, New Sweden supported the Susquehannocks in their military defeat of the English colony of Maryland.
  Fact 0.9: In 1648, the Dutch built Fort Beversreede on the west bank of the Delaware.
  Fact 0.10: Fort Beversreede was south of the Schuylkill, near the present-day Eastwick section of Philadelphia.
  Fact 0.11: The Dutch built Fort Beversreede to reassert their dominion over the area.
  Fact 0.12: The Swedes responded by building Fort Nya Korsholm.
  Fact 0.13: Fort Nya Korsholm was named New Korsholm after a town that is now in Finland.
  Fact 0.14: In 1655, a Dutch military campaign led by New Netherland Director-General Peter Stuyvesant took control of the Swedish colony.
  Fact 0.15: The 1655 Dutch campaign ended the Swedish colony's claim to independence.
  Fact 0.16: After 1655, the Swedish and Finnish settlers continued to have their own militia, religion, and court.
  Fact 0.17: The Swedish and Finnish settlers enjoyed substantial autonomy under the Dutch.
  Fact 0.18: The English conquered the New Netherland colony in 1664.
  Fact 0.19: The situation did not really change until 1682.
  Fact 0.20: In 1682, the area was included in William Penn's charter for Pennsylvania.
Sentence 1: At Seven, commonly stylised as @Seven, was a New Zealand comedy show where Petra Bagust and other comedians present the "real news" from the last 24 hours from New Zealand and the rest of the world. The show replaced "Campbell Live", a New Zealand current-affairs program for the Summer Holidays in 2009/2010 whilst "Campbell Live" took a break. "@Seven" finished for the 2009/2010 summer holiday break on 22 January 2010 and was replaced with the normal TV3 7pm show, "Campbell Live". "@Seven" did not return the following summer break instead TV3 screened re-runs of "Modern Family".
  Fact 1.0: At Seven, commonly stylised as @Seven, was a New Zealand comedy show.
  Fact 1.1: On At Seven, Petra Bagust and other comedians presented the 'real news' from the last 24 hours from New Zealand and the rest of the world.
  Fact 1.2: At Seven replaced Campbell Live, a New Zealand current-affairs program, for the Summer Holidays in 2009/2010 while Campbell Live took a break.
  Fact 1.3: At Seven finished for the 2009/2010 summer holiday break on 22 January 2010.
  Fact 1.4: At Seven was replaced with the normal TV3 7pm show, Campbell Live.
  Fact 1.5: At Seven did not return the following summer break.
  Fact 1.6: Instead, TV3 screened re-runs of Modern Family during the following summer break.
Sentence 2: The history of New Zealand dates back at least 700 years to when it was discovered and settled by Polynesians, who developed a distinct Māori culture centred on kinship links and land. The first European explorer to sight New Zealand was Dutch navigator Abel Tasman on 13 December 1642. The Dutch were also the first non-natives to explore and chart New Zealand's coastline. Captain James Cook, who reached New Zealand in October 1769 on the first of his three voyages, was the first European explorer to circumnavigate and map New Zealand. From the late 18th century, the country was regularly visited by explorers and other sailors, missionaries, traders and adventurers. In 1840 the Treaty of Waitangi was signed between the British Crown and various Māori chiefs, bringing New Zealand into the British Empire and giving Māori the same rights as British subjects. There was extensive British settlement throughout the rest of the century and into the early part of the next century. War and the imposition of a European economic and legal system led to most of New Zealand's land passing from Māori to Pākehā (European) ownership, and most Māori subsequently became impoverished.
  Fact 2.0: The history of New Zealand dates back at least 700 years.
  Fact 2.1: New Zealand was discovered and settled by Polynesians.
  Fact 2.2: The Polynesians who settled New Zealand developed a distinct Māori culture centred on kinship links and land.
  Fact 2.3: The first European explorer to sight New Zealand was Dutch navigator Abel Tasman, on 13 December 1642.
  Fact 2.4: The Dutch were the first non-natives to explore and chart New Zealand's coastline.
  Fact 2.5: Captain James Cook reached New Zealand in October 1769 on the first of his three voyages.
  Fact 2.6: Captain James Cook was the first European explorer to circumnavigate and map New Zealand.
  Fact 2.7: From the late 18th century, the country was regularly visited by explorers and other sailors, missionaries, traders and adventurers.
  Fact 2.8: In 1840, the Treaty of Waitangi was signed between the British Crown and various Māori chiefs.
  Fact 2.9: The Treaty of Waitangi brought New Zealand into the British Empire.
  Fact 2.10: The Treaty of Waitangi gave Māori the same rights as British subjects.
  Fact 2.11: There was extensive British settlement throughout the rest of the 19th century and into the early part of the next century.
  Fact 2.12: War and the imposition of a European economic and legal system led to most of New Zealand's land passing from Māori to Pākehā (European) ownership.
  Fact 2.13: Most Māori subsequently became impoverished.

Retrieved items:
<item 1>
New Netherland
who had been dispatched to secure the valley. Many Dutch settlers were sold into slavery in Virginia on Carr's orders, and an entire Mennonite settlement was
wiped out, led by Pieter Corneliszoon Plockhoy near modern Lewes, Delaware. The 1667 Treaty of Breda ended the Second Anglo - Dutch War; the Dutch did not press
their claims on New Netherland, and the status quo was maintained, with the Dutch occupying Suriname and the nutmeg island of Run.
</item 1>

<item 2>
Seven Seconds (TV series)
Seven Seconds is an American crime drama web television series that follows the people involved in investigating the death of a young black boy and the boy's
family as they reel after the loss. Veena Sud is the series' creator and executive producer / showrunner, and Gavin O'Connor is the director and executive
producer. The series, produced by Fox 21 Television Studios, is based on the Russian movie The Major (2013), written and directed by Yuri Bykov. The first
season, consisting of 10 episodes, was released on Netflix on February 23, 2018.
</item 2>

<item 3>
Philadelphia
Southeastern Pennsylvania was assigned the 215 area code in 1947 when the North American Numbering Plan of the "Bell System" went into effect. The geographic
area covered by the code was split nearly in half in 1994 when area code 610 was created, with the city and its northern suburbs retaining 215. Overlay area
code 267 was added to the 215 service area in 1997, and 484 was added to the 610 area in 1999. A plan in 2001 to introduce a third overlay code to both service
areas (area code 445 to 215, area code 835 to 610) was delayed and later rescinded.
</item 3>

<item 4>
Nassau Valley Vineyards
Nassau Valley Vineyards was the first winery in the state of Delaware in the United States, and is currently the largest in the state. When jazz singer Peggy
Raley decided to open a winery in Delaware, she first had to get the local state legislature to pass a law allowing wineries in the state. By 1991 she drafted
the necessary legislation, and she obtained a license and opened the vineyard in 1993. Until October 2007, when Pizzadili Winery opened, it was the first and
only winery in the state. There are eight acres of property at the site, and it caters to the beach-bound tourist traffic in the area.
</item 4>

<item 5>
Wyoming, Delaware
Wyoming is a town in Kent County, Delaware, United States. It was named after the Wyoming Valley in Pennsylvania. It is part of the Dover, Delaware Metropolitan
Statistical Area. The population was 1,313 at the 2010 census.
</item 5>

<item 6>
Philadelphia
Europeans came to the Delaware Valley in the early 17th century, with the first settlements founded by the Dutch, who in 1623 built Fort Nassau on the Delaware
River opposite the Schuylkill River in what is now Brooklawn, New Jersey. The Dutch considered the entire Delaware River valley to be part of their New
Netherland colony. In 1638, Swedish settlers led by renegade Dutch established the colony of New Sweden at Fort Christina (present day Wilmington, Delaware) and
quickly spread out in the valley. In 1644, New Sweden supported the Susquehannocks in their military defeat of the English colony of Maryland. In 1648, the
Dutch built Fort Beversreede on the west bank of the Delaware, south of the Schuylkill near the present-day Eastwick section of Philadelphia, to reassert their
dominion over the area. The Swedes responded by building Fort Nya Korsholm, named New Korsholm after a town that is now in Finland.
</item 6>

<item 7>
@Seven
At Seven, commonly stylised as @Seven, was a New Zealand comedy show where Petra Bagust and other comedians present the "real news" from the last 24 hours from
New Zealand and the rest of the world. The show replaced "Campbell Live", a New Zealand current-affairs program for the Summer Holidays in 2009/2010 whilst
"Campbell Live" took a break. "@Seven" finished for the 2009/2010 summer holiday break on 22 January 2010 and was replaced with the normal TV3 7pm show,
"Campbell Live". "@Seven" did not return the following summer break instead TV3 screened re-runs of "Modern Family".
</item 7>

<item 8>
Philadelphia
The Philadelphia dialect, which is spread throughout the Delaware Valley and South Jersey, is part of Mid-Atlantic American English, and as such it is identical
in many ways to the Baltimore dialect. Unlike the Baltimore dialect, however, the Philadelphia accent also shares many similarities with the New York accent.
Thanks to over a century of linguistics data collected by researchers at the University of Pennsylvania, the Philadelphia dialect under sociolinguist William
Labov has been one of the best-studied forms of American English.[f]
</item 8>

<item 9>
Fort Delaware State Park
Fort Delaware State Park is a Delaware state park on Pea Patch Island in New Castle County, Delaware, in the United States. A fortress was built on Pea Patch
Island by the United States Army in 1815, near the conclusion of the War of 1812, to protect the harbors of Wilmington, Delaware and Philadelphia, Pennsylvania.
The fort was burned and rebuilt in the years prior to the American Civil War, and soon after the start of the war the fort was converted to a Prisoner of War
camp. Fort Delaware continued to protect the mouth of the Delaware River through World War I and II. Pea Patch Island and Fort Delaware was declared surplus
land by the United States Department of Defense in 1945.
</item 9>

<item 10>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 10>
=== END ITEM id=c5d7240745801020 ===

=== ITEM id=9da8d98daac7dab2 ===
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
Graph query row:
subject: Siddhi Savetsila
fact: birth_city
value: Bangkok
country: Thailand
</item 1>

<item 2>
Lost (TV series)
Lost was filmed on Panavision 35 mm cameras almost entirely on the Hawaiian island of Oahu given the easily accessible, wide diversity of filming locations. The
original island scenes for the pilot were filmed at Mokulē'ia Beach, near the northwest tip of the island. Later beach scenes take place in secluded spots of
the famous North Shore. Cave scenes in the first season were filmed on a sound stage built at a Xerox parts warehouse, which had been empty since an employee
mass shooting took place there in 1999.  In 2006, the sound-stage and production offices moved to the Hawaii Film Office-operated Hawaii Film Studio, where the
sets depicting Season 2's "Swan Station" and Season 3's "Hydra Station" interiors were built.Various urban areas in and around Honolulu are used as stand-ins
for locations around the world, including California, New York, Iowa, Miami, South Korea, Iraq, Nigeria, United Kingdom, Paris, Thailand, Berlin, Maldives, and
Australia.
</item 2>

<item 3>
South Beach, Florida
South Beach is a census-designated place (CDP) on Orchid Island in Indian River County, Florida, United States. The population was 3,501 at the 2010 census. It
is ranked tenth in Florida locations by per capita income as of 2010.
</item 3>

<item 4>
Snow White and the Huntsman
Principal photography took place in the United Kingdom. The beach scenes were predominantly filmed in Pembrokeshire, on the Marloes Sands beach near the village
of Marloes between September 26 and 29, 2011. Though the beach was not closed to the public during filming, as filming progressed, certain parts were advised to
be off limits. A computer - generated castle was set on nearby Gateholm island. A field above the beach was used for production purposes, and a special wooden
ramp was built for vehicles and horses to access the beach. The film used academic consultants from the University of Chichester and the University of Oxford
for back - up research on fairy tales and medieval battles. The English band Florence and the Machine recorded ``Breath of Life ''exclusively for the film,
which was reportedly inspired by Theron's character Queen Ravenna.
</item 4>

<item 5>
Sundance Beach
Sundance Beach is a summer village in Alberta, Canada. It is located on the northern shore of Pigeon Lake. Mission Beach is a locality within the summer
village.
</item 5>

<item 6>
Grease (film)
The opening beach scene was shot at Malibu's Leo Carrillo State Beach, making explicit reference to From Here to Eternity. The exterior Rydell scenes, including
the basketball, baseball and track segments, were shot at Venice High School in Venice, California, while the Rydell interiors, including the high school dance,
were filmed at Huntington Park High School. The sleepover was shot at a private house in East Hollywood. The Paramount Pictures studio lot was the location of
the scenes that involve Frosty Palace and the musical numbers ``Greased Lightning ''and`` Beauty School Dropout''. The drive - in movie scenes were shot at the
Burbank Pickwick Drive - In (it was closed and torn down in 1989 and a shopping center took its place). The race was filmed at the Los Angeles River, between
the First and Seventh Street Bridges, where many other films have been shot. The final scene where the carnival took place used John Marshall High School. And
due to budget cuts a short scene was filmed at Hazard Park in Los Angeles.
</item 6>

<item 7>
Sylvan Beach Union Chapel
Sylvan Beach Union Chapel is a historic interdenominational church building located at Sylvan Beach in Oneida County, New York. It opened on July 3, 1887 and
worship services have been held there every summer since then. The film "The Sterile Cuckoo" starring Liza Minnelli was shot in part at the church.
</item 7>

<item 8>
The Beach (film)
The Beach is a 2000 English - language drama film directed by Danny Boyle and based on the 1996 novel of the same name by Alex Garland, which was adapted for
the film by John Hodge. The film stars Leonardo DiCaprio, Tilda Swinton, Virginie Ledoyen, Guillaume Canet, and Robert Carlyle. It was filmed on the Thai island
Koh Phi Phi.
</item 8>

<item 9>
Sabaka
Sabaka is a 1954 American adventure film written, directed and co-produced by Frank Ferrin that was shot on location in India. Ferrin also produced and directed
the television show "Andy's Gang" where Nino Marcel as Gunga Ram's series of Indian adventures appeared on the show. The film was originally released as The
Hindu in 1953.
</item 9>

<item 10>
The Beach (film)
Controversy arose during the making of the film due to 20th Century Fox's bulldozing and landscaping of the natural beach setting of Ko Phi Phi Leh to make it
more ``paradise - like ''. The production altered some sand dunes and cleared some coconut trees and grass to widen the beach. Fox set aside a fund to
reconstruct and return the beach to its natural state; however, lawsuits were filed by environmentalists who believed the damage to the ecosystem was permanent
and restoration attempts had failed. Following shooting of the film, there was a clear flat area at one end of the beach that was created artificially with an
odd layout of trees which was never rectified, and the entire area remained damaged from the original state until the tsunami of 2004.
</item 10>
=== END ITEM id=9da8d98daac7dab2 ===

=== ITEM id=cc70154d767d7cfe ===
Gold sentences and facts:
Sentence 0: During their expedition, Guevara and Granado encounter the poverty of the indigenous peasants, and the movie assumes a greater seriousness once the men gain a better sense of the disparity between the ``haves ''(to which they belong) and the obviously exploited`` have - nots'' (who make up the majority of those they encounter) by traveling on foot. In Chile, for instance, they encounter a penniless and persecuted couple forced onto the road because of their communist beliefs. In a fire - lit scene, Guevara and Granado ashamedly admit to the couple that they are not out looking for work as well. The duo then accompanies the couple to the Chuquicamata copper mine, where Guevara becomes angry at the treatment of the workers.
  Fact 0.0: During their expedition, Guevara and Granado encounter the poverty of indigenous peasants.
  Fact 0.1: The movie assumes a greater seriousness once Guevara and Granado gain a better sense of the disparity between the haves and the have-nots.
  Fact 0.2: Guevara and Granado belong to the haves.
  Fact 0.3: The have-nots are exploited and make up the majority of the people Guevara and Granado encounter.
  Fact 0.4: Guevara and Granado gain this sense of disparity by traveling on foot.
  Fact 0.5: In Chile, Guevara and Granado encounter a penniless and persecuted couple.
  Fact 0.6: The couple is forced onto the road because of their communist beliefs.
  Fact 0.7: In a fire-lit scene, Guevara and Granado ashamedly admit to the couple that they are not out looking for work as well.
  Fact 0.8: Guevara and Granado then accompany the couple to the Chuquicamata copper mine.
  Fact 0.9: Guevara becomes angry at the treatment of the workers at the Chuquicamata copper mine.
Sentence 1: San Clemente is a city and commune administered by the municipality of San Clemente, located in the Talca Province of Chile's Maule Region.
  Fact 1.0: San Clemente is a city and commune.
  Fact 1.1: San Clemente is administered by the municipality of San Clemente.
  Fact 1.2: San Clemente is located in the Talca Province of Chile's Maule Region.

Retrieved items:
<item 1>
Roberto Clemente
Roberto Clemente Clemente in the U.S. Marine Corps Reserve, 1958 Right fielder Born: (1934 - 08 - 18) August 18, 1934 Barrio San Antón, Carolina, Puerto Rico
Died: December 31, 1972 (1972 - 12 - 31) (aged 38) San Juan, Puerto Rico Batted: Right Threw: Right MLB debut April 17, 1955, for the Pittsburgh Pirates Last
MLB appearance October 3, 1972, for the Pittsburgh Pirates MLB statistics Batting average.
</item 1>

<item 2>
Cuyamaca Outdoor School
Opened in 1946, Cuyamaca Outdoor School, the first Outdoor School in California and the only Outdoor School in San Diego County that is certified by ROSS
(Residential Outdoor Science Schools) and COSA (California Outdoor Schools Administration), is owned by San Diego County Office of Education and located in the
Cuyamaca Rancho State Park and Cleveland National Forest in Descanso, California. During the school year students, generally 6th graders, come to learn subjects
related to outdoor education, staying between four and five days. On campus there are several dormitory facilities, a dining hall, multipurpose room, activity
building and infirmary. The construction of several new buildings on campus has been "certified gold" by the U.S. Green Building Council.
</item 2>

<item 3>
Ulises Solís
José Ulises Solís Perez (born August 28, 1981 in Guadalajara, Jalisco, Mexico) is a Mexican professional boxer and is the current IBF light Flyweight champion.
He recently got into a street fight with light middleweight champ Saul Alvarez and had his jaw broken. He plans on pressing charges against Alvarez. His brother
also is current WBA Super Featherweight Champion Jorge Solís.
</item 3>

<item 4>
Mission San Luis Obispo de Tolosa
Father Serra sent an expedition down south to San Luis Obispo to start building the mission. On September 1, 1772, a cross was erected near San Luis Obispo
Creek and Father Junípero Serra celebrated the first mass, marking the site as the destination for yet another mission. However, briefly following the first
mass, Father Junípero Serra returned to San Diego and left the responsibility of the mission's construction to Father Jose Cavaller. Father Cavaller, five
soldiers, and two neophytes began building what is now Mission San Luis Obispo de Tolosa. Father Cavaller received help in the building of the Mission from the
local friendly tribe, the Chumash Indians. The Chumash helped construct palisades, which would serve as temporary buildings for the Mission. However, due to
several Indian tribes which were determined to get rid of European settlers, they set these buildings ablaze. Because of this, Father Cavaller was forced to
rebuild the buildings using adobe and tile structures.
</item 4>

<item 5>
Corona del Mar State Beach
Corona del Mar State Beach (Spanish for the Crown of the Sea) is a protected beach in the state park system of California, United States. It is located in
Corona del Mar, Newport Beach, and operated by the city of Newport Beach. The park was established in 1947.
</item 5>

<item 6>
Hoyos
Hoyos is a municipality located in the province of Cáceres, Extremadura, Spain. According to the 2005 census (INE), the municipality has a population of 988
inhabitants. It is the administrative capital of the Sierra de Gata.
</item 6>

<item 7>
Antelope Wells, New Mexico
Antelope Wells is a small unincorporated community in Hidalgo County, New Mexico, United States. The community is located along the Mexico – United States
border, in the New Mexico Bootheel region, located across the border from the small settlement of El Berrendo, Chihuahua, Mexico. Despite its name, there are
neither antelope nor wells in the area. The name comes from an old ranch, located north of the current community. The only inhabitants of the community are
United States Customs and Border Protection employees.
</item 7>

<item 8>
Hugo Casillas
Hugo Casillas (born December 8, 1981 in Guadalajara, Jalisco) is a Mexican soccer player who currently plays defense for Anaheim Bolts of the Professional Arena
Soccer League.
</item 8>

<item 9>
Pasaje
Pasaje is a small town in the lowlands of the El Oro Province, Ecuador. Pasaje is the seat of the Pasaje Canton. It is located on the border of the Jubones
River.
</item 9>

<item 10>
Mission San Juan Capistrano
Mission San Juan Capistrano Mission San Juan Capistrano Location in California Mission San Juan Capistrano (the US) Show map of California Show map of the US
Show all Location 26801 Ortega Hwy.
</item 10>

<item 11>
Manuel Balbi
Manuel Balbi (born March 13, 1978, Guadalajara, Jalisco, Mexico), is a Mexican actor, known for Seres: Genesis (2010), Casi treinta (2014) and Agua y aceite
(2002).
</item 11>

<item 12>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 12>

<item 13>
Clements, California
Clements is an unincorporated community in San Joaquin County, California, United States. Clements is located on California State Route 12 and California State
Route 88 east-northeast of Lodi. Although it is unincorporated, Clements has a post office with ZIP code 95227.
</item 13>

<item 14>
Capitan, New Mexico
Capitan is a village in Lincoln County, New Mexico, United States, located north of the Lincoln National Forest between the Capitan and Sacramento Mountains at
an elevation of 6,530 feet (1,990 m). The population was 1,443 at the 2000 census. Capitan was founded in the 1890s and incorporated in 1941.
</item 14>

<item 15>
San Clemente, Chile
San Clemente is a city and commune administered by the municipality of San Clemente, located in the Talca Province of Chile's Maule Region.
</item 15>

<item 16>
Santa Monica, California
Around the start of the 20th century, a growing population of Asian Americans lived in or near Santa Monica and Venice. A Japanese fishing village was located
near the Long Wharf while small numbers of Chinese lived or worked in both Santa Monica and Venice. The two ethnic minorities were often viewed differently by
White Americans who were often well-disposed towards the Japanese but condescending towards the Chinese. The Japanese village fishermen were an integral
economic part of the Santa Monica Bay community.
</item 16>

<item 17>
San Diego
The first European to visit the region was Portuguese-born explorer Juan Rodríguez Cabrillo sailing under the flag of Castile. Sailing his flagship San Salvador
from Navidad, New Spain, Cabrillo claimed the bay for the Spanish Empire in 1542, and named the site 'San Miguel'. In November 1602, Sebastián Vizcaíno was sent
to map the California coast. Arriving on his flagship San Diego, Vizcaíno surveyed the harbor and what are now Mission Bay and Point Loma and named the area for
the Catholic Saint Didacus, a Spaniard more commonly known as San Diego de Alcalá. On November 12, 1602, the first Christian religious service of record in Alta
California was conducted by Friar Antonio de la Ascensión, a member of Vizcaíno's expedition, to celebrate the feast day of San Diego.
</item 17>

<item 18>
Cape Fanning
Cape Fanning () is a cape which forms the north side of the entrance to Violante Inlet, on the east coast of Palmer Land, Antarctica. It was discovered by the
United States Antarctic Service in a flight from East Base on December 30, 1940, and was named by the Advisory Committee on Antarctic Names for Edmund Fanning,
of Stonington, CT, and New York City, who in addition to actual Antarctic exploration in connection with his sealing and whaling business also vigorously
promoted exploration by others under both private and public auspices. His book, "Voyages Round the World", published in 1833, is an authoritative work on early
American Antarctic exploration.
</item 18>

<item 19>
Seama, New Mexico
Seama is a census-designated place (CDP) in Cibola County, New Mexico, United States. The population was 465 at the 2010 census.
</item 19>

<item 20>
First Battle of Mesilla
Following the secession of Texas in February 1861 and its joining the Confederacy, a battalion of the 2nd Texas Mounted Rifles under Lieutenant Colonel John R.
Baylor was sent to occupy the series of forts along the western Texas frontier which had been abandoned by the Union Army. Baylor's orders from the Department
of Texas commander, Colonel Earl Van Dorn, allowed him to advance into New Mexico in order to attack the Union forts along the Rio Grande if he thought the
situation called for such measures. Convinced that the Union force at Fort Fillmore would soon attack, Baylor decided to take the initiative and launch an
attack of his own.
</item 20>

<item 21>
Mission San Carlos Borromeo de Carmelo
1770 Founding priest (s) Father Presidente Junípero Serra Founding Order Second Headquarters of the Alta California Mission System 1771 -- 1815; 1819 -- 1824;
1827 -- 1830 Military district Third Native tribe (s) Spanish name (s) Esselen, Ohlone Costeño Native place name (s) Ekheya Baptisms 3,827 Marriages 1,032
Burials 2,837 Secularized 1834 Returned to the Church 1859 Governing body Roman Catholic Diocese of Monterey Current use Parish Church / Minor Basilica U.S.
National Register of Historic Places Official name: Carmel Mission Designated October 15, 1966 Reference no. 66000214 U.S. National Historic Landmark Designated
October 9, 1960 California Historical Landmark Reference no. 135 Website http://carmelmission.org
</item 21>

<item 22>
San Jose Earthquakes
The San Jose Earthquakes are an American professional soccer team based in San Jose, California, United States, that competes as a member of the Western
Conference of Major League Soccer (MLS). The franchise began play in 1996 (originally as the San Jose Clash) as one of the charter clubs of the league. The
Earthquakes took part in the first game in MLS history, defeating D.C. United 1–0. The Earthquakes have won two MLS Cup titles, in 2001 and 2003, and two
Supporters' Shields in 2005 and 2012. In 2002, the team played in its first CONCACAF Champions Cup (now called the CONCACAF Champions League), making it to the
quarterfinals.
</item 22>

<item 23>
Costa Ricans
Costa Ricans (Spanish: Costarricenses), also called Ticos, are from a multiethnic Spanish speaking nation in Central America called Costa Rica. Costa Ricans are
predominantly mestizos, whites and castizos (halfway between white and mestizo), but their country is considered a multiethnic society, which means that it is
home to people of many different ethnic backgrounds. As a result, modern - day Costa Ricans do not consider their nationality as an ethnicity but as a
citizenship with various ethnicities. Costa Rica has four small minority groups: Mulattoes, Blacks, Asians, and Amerindians. In addition to the ``Indigenas '',
whites, mestizos, blacks and mulattoes, Costa Rica is also home to thousands of Asians. Most of the Chinese and Indians now living in the country are
descendants of those that arrived during the 19th century as migrant workers.
</item 23>

<item 24>
Dillon Beach, California
Dillon Beach is a census-designated place (CDP) in Marin County, California, United States. Dillon Beach is located west of Tomales, at an elevation of 89 feet
(27 m). The population was 283 at the 2010 census. Dillon Beach was named after the founder, George Dillon, who settled there in 1858. The area includes a
public access beach, as well as a private beach resort, the only private beach in California.
</item 24>

<item 25>
Villa Celiera
Villa Celiera is a "comune" and town in the province of Pescara in the Abruzzo region of Italy. It is located in the Gran Sasso e Monti della Laga National
Park. The economy is based on agriculture (potatoes, cereals) and animal husbandry. The town mayor is Domenico Vespa.
</item 25>

<item 26>
Julio Terrazas Sandoval
Julio Terrazas Sandoval (March 7, 1936 – December 9, 2015) was a Cardinal Priest and Archbishop Emeritus of the Roman Catholic Archdiocese of Santa Cruz de la
Sierra in the Roman Catholic Church.
</item 26>

<item 27>
Guijo de Santa Bárbara
Guijo de Santa Bárbara is a municipality located in the province of Cáceres, Extremadura, Spain. According to the 2005 census (INE), the municipality has a
population of 429 inhabitants.
</item 27>

<item 28>
Silvestre De León
Silvestre De León was born in 1802 in Texas, the third child of empresario Martín De León and his wife Patricia de la Garza De León. Older brother Fernando De
León had been born in Mexico in 1798. Sister Candelaria, who married José Miguel Aldrete, was born in Texas in 1800. They would eventually be joined by two more
brothers: Felix (1806) and Agapito (1808). Five more sisters would also be born into the family: Guadalupe (1804) who married Desedrio Garcia; Maria (1810) who
married Rafael Manchola; Refugia (1812) who married José María Jesús Carbajal; Augustina (1814) who married Plácido Benavides; and Francisca (1818) who married
Vincente Dosal.
</item 28>

<item 29>
Isla Palenque
Isla Palenque is located off the western Pacific shore of Panama, near the border of Costa Rica, in the Gulf of Chiriquí. Isla Boca Brava is just to the north,
connected to Isla Palenque by a tombolo. The island is approximately , with of coastline and over of beaches. Most of the island is covered with mature tropical
forest; other ecosystems on the island include mangroves, lagoons, and littoral forest.
</item 29>

<item 30>
Mission San Francisco de Asís
Mission San Francisco de Asís, or Mission Dolores, is the oldest surviving structure in San Francisco and the sixth religious settlement established as part of
the California chain of missions. The Mission was founded on October 9, 1776, by Lieutenant José Joaquin Moraga and Francisco Palóu (a companion of Junípero
Serra), both members of the de Anza Expedition, which had been charged with bringing Spanish settlers to Alta (upper) California, and evangelizing the local
Natives, the Ohlone. Some of the Mission's buildings have been turned into business including a print shop, and several saloons.
</item 30>

<item 31>
Lumaco
Lumaco is a town and commune in Malleco Province in the Araucanía Region of Chile. Its name in Mapudungun means "water of "luma"". Lumaco is located to
northeast of Temuco and from Angol. It shares a boundary to the north with the communes of Purén and Los Sauces, to the east with Traiguén and Galvarino, to the
south with Cholchol and Carahue in Cautin Province, and the west with Tirúa and Contulmo in the Arauco Province of the Biobío Region.
</item 31>

<item 32>
Naval Auxiliary Landing Field San Clemente Island
Naval Auxiliary Landing Field (NALF) San Clemente Island , also known as Frederick Sherman Field, is a military airport located on San Clemente Island, in Los
Angeles County, California, USA. It has been owned by the United States Navy since 1937, but came into its current importance during the past decade. It is the
Navy's only remaining live fire range. San Clemente is the southernmost Channel Island, covering 57 square miles (150 km²). The island is approximately 21 nmi
(39 km) long and is 4.5 nmi (8 km) across at its widest point. It lies 55 nmi (102 km) south of Long Beach and 68 nmi (130 km) west of San Diego, California.
</item 32>

<item 33>
Félix Enríquez Alcalá
Félix Enríquez Alcalá (sometimes credited as Felix Alcala) (born March 7, 1951 in Bakersfield, California) is an American film and television director.
</item 33>

<item 34>
Tejerina
Tejerina is a village situated in the north of Spain, which belongs to the León province and to the Prioro municipality, which also forms part of the Riaño
shire.
</item 34>

<item 35>
Dean Sanpei
Dean Sanpei is an American politician and a Republican member of the Utah House of Representatives representing District 63 since his June 10, 2010 appointment
to fill the vacancy caused by the resignation of Stephen Clark. He lives in Provo with his wife, Hinckley, and their two children: Joelle and Timothy.
</item 35>

<item 36>
San Diego
The members of the city council are each elected from single member districts within the city. The mayor and city attorney are elected directly by the voters of
the entire city. The mayor, city attorney, and council members are elected to four-year terms, with a two-term limit. Elections are held on a non-partisan basis
per California state law; nevertheless, most officeholders do identify themselves as either Democrats or Republicans. In 2007, registered Democrats outnumbered
Republicans by about 7 to 6 in the city, and Democrats currently (as of 2015[update]) hold a 5-4 majority in the city council. The current mayor, Kevin
Faulconer, is a Republican.
</item 36>

<item 37>
Lompico, California
Lompico is a census-designated place (CDP) in Santa Cruz County, California. Lompico sits at an elevation of . Lompico shares the 95018 ZIP code with Felton.
Lompico was founded in 1927. It is in area code 831. The 2010 United States census reported Lompico's population was 1,137.
</item 37>

<item 38>
Area code 951
Area code 951 is a California telephone area code that was split from area code 909 on July 17, 2004. It covers western Riverside County, including, Beaumont,
Corona, Canyon Lake, Riverside, Temescal Canyon, Woodcrest, Arlington, Mira Loma, Moreno Valley, Perris, Sun City, Lake Elsinore, Wildomar, Murrieta, Temecula,
San Jacinto, Hemet, Lakeview, Nuevo, Norco, Banning, Eastvale, Quail Valley, and Idyllwild.
</item 38>

<item 39>
Mission San Juan Capistrano
Founding priest (s) Fermín Lasuén (1st) Father Presidente Junípero Serra and Gregório Amúrrio (2nd) Founding Order Seventh Military district First Native tribe
(s) Spanish name (s) Acjachemen Juaneño Native place name (s) Quanís Savit, Sajavit Baptisms 4,340 Confirmations 1,182 Marriages 1,153 Burials 3,126 Neophyte
population 900 Secularized 1833 Returned to the Church 1865 Governing body Roman Catholic Diocese of Orange Current use Chapel / Museum U.S. National Register
of Historic Places Designated September 3, 1971 Reference no. 71000170 California Historical Landmark Reference no. # 200 Website http://www.missionsjc.com
</item 39>

<item 40>
Love Around
"Love Around" was filmed entirely on location in Taiwan. Asia FM 92.7, the radio station depicted in the drama is an actual free to air radio station in Taiwan
with its headquarters and broadcasting station in Taoyuan City, Taoyuan County. The building and set used in the drama to depict the radio station is actually
an office building located at 257 Xinhu 2nd Rd., Neihu District, Taipei City, which is only a few blocks from Sanlih's broadcasting headquarters in the Neihu
District of Taipei. The resort that Zhou Zhen owns is the former "Leo Ocean Resort" now called "EHR Hotels & Resorts Yilan", located in Yilan County. The homes
of both main lead characters are located in the newly developed area of Danshui District New Taipei City.
</item 40>

<item 41>
Valdes Peninsula
The coastline is inhabited by marine mammals, like sea lions, elephant seals and fur seals. Southern right whales can be found in Golfo Nuevo and Golfo San
José, protected bodies of water located between the peninsula and the Patagonian mainland. These baleen whales come here between May and December, for mating
and giving birth, because the water in the gulf is quieter and warmer than in the open sea. Orcas can be found off the coast, in the open sea off the peninsula.
In this area, they are known to beach themselves on shore to capture sea lions and elephant seals.
</item 41>

<item 42>
Province of Toledo
Toledo is a province of central Spain, in the western part of the autonomous community of Castile–La Mancha. It is bordered by the provinces of Madrid, Cuenca,
Ciudad Real, Badajoz, Cáceres, and Ávila. Its capital is the city of Toledo.
</item 42>

<item 43>
Sundance Beach
Sundance Beach is a summer village in Alberta, Canada. It is located on the northern shore of Pigeon Lake. Mission Beach is a locality within the summer
village.
</item 43>

<item 44>
San Francisco
San Francisco is located on the West Coast of the United States at the north end of the San Francisco Peninsula and includes significant stretches of the
Pacific Ocean and San Francisco Bay within its boundaries. Several picturesque islands—Alcatraz, Treasure Island and the adjacent Yerba Buena Island, and small
portions of Alameda Island, Red Rock Island, and Angel Island—are part of the city. Also included are the uninhabited Farallon Islands, offshore in the Pacific
Ocean. The mainland within the city limits roughly forms a "seven-by-seven-mile square", a common local colloquialism referring to the city's shape, though its
total area, including water, is nearly .
</item 44>

<item 45>
Sergio Furlan
Sergio Furlan (born 29 February 1940) is an Italian former sailor who competed in the 1964 Summer Olympics. Aged 24, he represented Italy in the Mixed Three
Person Keelboat where his team placed 6th.
</item 45>

<item 46>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 46>

<item 47>
Devil's Slide (California)
Devil's Slide is a coastal promontory in California, United States. It lies on the San Mateo County coast between Pacifica and Montara.
</item 47>

<item 48>
Tamanique
Tamanique is a municipality in the La Libertad department of El Salvador, about 17 miles northwest of El Puerto La Libertad. Tamanique is known for coffee
growing and avocado trees. Its population is 5,000 (including surrounding areas).
</item 48>

<item 49>
Los Alamos, California
Los Alamos (Spanish for "The Cottonwoods") is a census-designated place (CDP) in Santa Barbara County, California, United States. Although located in the Los
Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community. Los Alamos is also connected to other cities
Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities. It is northwest of Los Angeles and south of San Francisco. The population was
1,890 at the 2010 census, up from 1,372 at the 2000 census.
</item 49>

<item 50>
Sobrado, A Pobra de Trives
Sobrado (San Salvador) is a parish in A Pobra de Trives municipality, Ourense province, Galicia region of north-west Spain. It lies towards the north-east of
the province.
</item 50>

<item 51>
El Granada, California
El Granada is a census-designated place (CDP) in the coastal area of northern San Mateo County, California, United States. The population was 5,467 at the 2010
census.
</item 51>

<item 52>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 52>

<item 53>
Spanish missions in California
The Spanish missions in California comprise a series of 21 religious outposts or missions established between 1769 and 1833 in today's U.S. State of California.
Founded by Catholic priests of the Franciscan order to evangelize the Native Americans, the missions led to the creation of the New Spain province of Alta
California and were part of the expansion of the Spanish Empire into the most northern and western parts of Spanish North America.
</item 53>

<item 54>
Guam
Post-European-contact Chamorro culture is a combination of American, Spanish, Filipino, other Micronesian Islander and Mexican traditions, with few remaining
indigenous pre-Hispanic customs. These influences are manifested in the local language, music, dance, sea navigation, cuisine, fishing, games (such as batu,
chonka, estuleks, and bayogu), songs and fashion. During Spanish colonial rule (1668–1898) the majority of the population was converted to Roman Catholicism and
religious festivities such as Easter and Christmas became widespread. Post-contact Chamorro cuisine is largely based on corn, and includes tortillas, tamales,
atole and chilaquiles, which are a clear influence from Spanish trade between Mesoamerica and Asia. The modern Chamorro language is a Malayo-Polynesian language
with much Spanish and Filipino influence. Many Chamorros also have Spanish surnames because of their conversion to Roman Catholic Christianity and the adoption
of names from the Catálogo alfabético de apellidos, a phenomenon also common to the Philippines.
</item 54>

<item 55>
San Luis Bridge
The San Luis Bridge, also known as State Bridge or Bridge over Culebra Creek, is a historic open spandrel arch bridge that crosses Culebra Creek in San Luis,
Colorado. It was built in 1911 as a road bridge, but now serves pedestrian traffic. It is listed on the National Register of Historic Places.
</item 55>

<item 56>
Weldon, California
Weldon is a census-designated place (CDP) in Kern County, California, United States. It sits at the southeast tip of Lake Isabella. Weldon is located
east-southeast of Wofford Heights, at an elevation of . The population was 2,642 at the 2010 census, up from 2,387 at the 2000 census.
</item 56>

<item 57>
Clear Springs, Texas
Clear Springs is a historic settlement in Guadalupe County, Texas, United States. It is part of the San Antonio Metropolitan Statistical Area. It shares its
name with the nearby Clear Springs Air Force Base.
</item 57>

<item 58>
San Diego
With an estimated population of 1,381,069 as of July 1, 2014, San Diego is the eighth-largest city in the United States and second-largest in California. It is
part of the San Diego–Tijuana conurbation, the second-largest transborder agglomeration between the US and a bordering country after Detroit–Windsor, with a
population of 4,922,723 people. San Diego is the birthplace of California and is known for its mild year-round climate, natural deep-water harbor, extensive
beaches, long association with the United States Navy and recent emergence as a healthcare and biotechnology development center.
</item 58>

<item 59>
Roman Catholic Diocese of San Luis
The Roman Catholic Diocese of San Luis, is located in the city of San Luis, capital city of San Luis Province in the Cuyo region of Argentina.
</item 59>

<item 60>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 60>

<item 61>
Mission San Juan Capistrano
San Juan Capistrano, California 92675 Coordinates 33 ° 30 ′ 10 ''N 117 ° 39 ′ 46'' W ﻿ / ﻿ 33.50278 ° N 117.66278 ° W ﻿ / 33.50278; - 117.66278 Coordinates: 33
° 30 ′ 10 ''N 117 ° 39 ′ 46'' W ﻿ / ﻿ 33.50278 ° N 117.66278 ° W ﻿ / 33.50278; - 117.66278 Name as founded La Misión de San Juan Capistrano de Sajavit English
translation The Mission of Saint John Capistrano of Sajavit Patron Saint John of Capestrano Nickname (s) ``Jewel of the Missions ''`` Mission of the Swallow''
``Mission of the Tragedies ''Founding date October 30, 1775 (1st) November 1, 1776 (2nd) it was the 4th mission.
</item 61>

<item 62>
San Diego
The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego
extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the
Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California
larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
</item 62>

<item 63>
Pedro Ferrero
Pedro Ferrero (born 21 March 1939) is a sailor from Argentina. Ferrero represented his country at the 1972 Summer Olympics in Kiel. Ferrero took 22nd place in
the Soling with Ricardo Boneo as helmsman and Héctor Campos as fellow crew member. Ferrero second appearance was during the 1976 Summer Olympics in Kingston.
Ferrero took 20th place in the Soling as helmsman with Andrés Robinson and Jorge Rão as fellow crew members. In the 1984 Summer Olympics in Long Beach,
California, Ferrero took 13th place in the Soling as helmsman with Alberto Llorens and Carlos Sanguinetti as fellow crew members. Ferrero his final Olympic
appearance came at the 1988 Summer Olympics in Pusan, Ferrero took 9th place in the Soling with Santiago Lange as helmsman and Raúl Lena as fellow crew member.
</item 63>

<item 64>
Summit, Arizona
Summit is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 3,702 at the 2000 census.
</item 64>

<item 65>
Foligno Cathedral
Foligno Cathedral () is a Roman Catholic cathedral situated on the Piazza della Repubblica in the center of Foligno, Italy. The cathedral, built on the site of
an earlier basilica, is dedicated to the patron saint of the city, the martyr Felician of Foligno (San Feliciano), who was buried here in 251 AD. It is the seat
of the Bishop of Foligno.
</item 65>

<item 66>
Santa Monica, California
Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the
area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two
different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast
day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were
reminiscent of the tears that Saint Monica shed over her son's early impiety.
</item 66>

<item 67>
San Diego
0.5% Pacific Islander (0.2% Guamanian, 0.1% Samoan, 0.1% Native Hawaiian), 12.3% from other races, and 5.1% from two or more races. The ethnic makeup of the
city was 28.8% Hispanic or Latino (of any race); 24.9% of the total population were Mexican American, and 0.6% were Puerto Rican.
</item 67>

<item 68>
Basilica del Santo Niño
The Basílica Minore del Santo Niño de Cebú (Minor Basilica of the Holy Child of Cebú) commonly known as the Santo Niño Basilica, is a minor basilica in Cebu
City in the Philippines that was founded in the 1565 by Fray Andrés de Urdaneta, O.S.A. and Fray Diego de Herrera, O.S.A.. The oldest Roman Catholic church in
the country, it is built on the spot where the image of the Santo Niño de Cebú was found during the expedition of Miguel López de Legazpi. The icon, a statuette
of the Child Jesus, is the same one presented by Ferdinand Magellan to the chief consort of Rajah Humabon upon the royal couple's christening on April 14, 1521.
It was found by a soldier named Juan de Camuz forty years later, preserved in a wooden box, after Legazpi had razed a local village. When Pope Paul VI made the
church a basilica in 1965, he declared it to be "the symbol of the birth and growth of Christianity in the Philippines."
</item 68>

<item 69>
Valencia
On 9 July 2006, during Mass at Valencia's Cathedral, Our Lady of the Forsaken Basilica, Pope Benedict XVI used, at the World Day of Families, the Santo Caliz, a
1st-century Middle-Eastern artifact that some Catholics believe is the Holy Grail. It was supposedly brought to that church by Emperor Valerian in the 3rd
century, after having been brought by St. Peter to Rome from Jerusalem. The Santo Caliz (Holy Chalice) is a simple, small stone cup. Its base was added in
Medieval Times and consists of fine gold, alabaster and gem stones.
</item 69>

<item 70>
Mission Nuestra Señora de la Soledad
Mission Nuestra Señora de la Soledad, known colloquially as the Soledad Mission or Mission Soledad, is a Spanish mission located near the present - day town of
Soledad, California. The mission was founded by the Franciscan order on October 9, 1791 to convert the Native Americans living in the area to Catholicism. It
was the thirteenth of California's Spanish missions, and is named for Mary, Our Lady of Solitude. The town of Soledad is named for the mission.
</item 70>

<item 71>
Santa Cruz de las Flores, Tlajomulco de Zúñiga, Jalisco
Santa Cruz de las Flores is the name of a town located south of Tlajomulco de Zuñiga, in the state of Jalisco, Mexico. It has been called Xochitlan, meaning
"Place of Flowers" ("xōchitl" is Nahuatl for flower ).
</item 71>

<item 72>
Santa Cruz de Moya
Santa Cruz de Moya is a municipality located in the province of Cuenca, Castile-La Mancha, Spain. According to the 2004 census (INE), the municipality has a
population of 423 inhabitants.
</item 72>

<item 73>
The Motorcycle Diaries (film)
During their expedition, Guevara and Granado encounter the poverty of the indigenous peasants, and the movie assumes a greater seriousness once the men gain a
better sense of the disparity between the ``haves ''(to which they belong) and the obviously exploited`` have - nots'' (who make up the majority of those they
encounter) by traveling on foot. In Chile, for instance, they encounter a penniless and persecuted couple forced onto the road because of their communist
beliefs. In a fire - lit scene, Guevara and Granado ashamedly admit to the couple that they are not out looking for work as well. The duo then accompanies the
couple to the Chuquicamata copper mine, where Guevara becomes angry at the treatment of the workers.
</item 73>

<item 74>
Francisco de Eliza
Francisco de Eliza y Reventa (1759 – February 19, 1825) was a Spanish naval officer, navigator, and explorer. He is remembered mainly for his work in the
Pacific Northwest. He was the commandant of the Spanish post in Nootka Sound on Vancouver Island, and led or dispatched several exploration voyages in the
region, including the Strait of Juan de Fuca and the Strait of Georgia.
</item 74>

<item 75>
Lime Kiln Valley AVA
The Lime Kiln Valley AVA is an American Viticultural Area located in the larger Cienega Valley AVA in San Benito County, California. This appellation spans and
was granted AVA status in 1982. The soil in the region is composed of foundations of limestone and dolomite with sandy, gravelly loam above. The area has a wide
diurnal temperature variation of up to , with daytime temperatures in to range during the summer growing seasons. The AVA is home to old vine Mourvedre
plantings.
</item 75>

<item 76>
Santiago Dam
Santiago Dam (also known as Santiago Creek Dam) is an earth/rockfill dam across Santiago Creek in Orange County, in the U.S. state of California, forming Irvine
Lake. The earth dam and its reservoir serve for flood control and recreational purposes. It lies upstream (southeast) from the city of Orange and north of
Irvine. Irvine Lake is the largest body of fresh water entirely in Orange County.
</item 76>

<item 77>
Fullerton Union High School
Fullerton Union High School is a public high school located in the Orange County, California city of Fullerton, United States operated by the Fullerton Joint
Union High School District.
</item 77>

<item 78>
Proof of Life
The Republic of Tecala, where most of Proof of Life is set, is a fictional South American country. Tecala has long been the scene of an internal conflict
between its government forces and the Liberation Army of Tecala (ELT). The ELT was originally a Marxist guerrilla group supported by the Soviet Union, but after
the Soviet Union's dissolution in 1991, the ELT's primary source of funding fell through, and they began kidnapping people for ransom to fund their operations.
A map seen in the film is that of Ecuador. The country's capital Quito was chosen along with the eastern jungle and the nearby city of Baños de Agua Santa in
the Ecuadorian Andes.
</item 78>

<item 79>
Montevideo
The State Railways Administration of Uruguay (AFE) operates three commuter rail lines, namely the Empalme Olmos, San Jose and Florida. These lines operate to
major suburban areas of Canelones, San José and Florida. Within the Montevideo city limits, local trains stop at Lorenzo Carnelli, Yatai (Step Mill), Sayago,
Columbus (line to San Jose and Florida), Peñarol and Manga (line Empalme Olmos) stations. The historic 19th century General Artigas Central Station located in
the neighbourhood of Aguada, six blocks from the central business district, was abandoned 1 March 2003 and remains closed. A new station, 500 metres (1,600 ft)
north of the old one and part of the Tower of Communications modern complex, has taken over the rail traffic.
</item 79>

<item 80>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 80>

<item 81>
Alcuéscar
Alcuéscar is a municipality located in the province of Cáceres, Extremadura, Spain. The town is on the Silver Route (the Via de la Plata) branch of the Camino
de Santiago, the pilgrimage trail to the burial place of St. James the Apostle.
</item 81>

<item 82>
Fresno, California
The population of Fresno grew from a 1960 census population of 134,000 to a 2000 census population of 428,000. With a census - estimated 2017 population of
527,438, Fresno is the fifth-most populous city in California, the most populous city in the Central Valley, the most populous inland city in California, and
the 34th-most populous city in the nation.
</item 82>

<item 83>
Cuevas de San Clemente
Cuevas de San Clemente is a municipality located in the province of Burgos, Castile and León, Spain. According to the 2004 census (INE), the municipality has a
population of 59 inhabitants.
</item 83>

<item 84>
San Diego
In May 1769, Gaspar de Portolà established the Fort Presidio of San Diego on a hill near the San Diego River. It was the first settlement by Europeans in what
is now the state of California. In July of the same year, Mission San Diego de Alcalá was founded by Franciscan friars under Junípero Serra. By 1797, the
mission boasted the largest native population in Alta California, with over 1,400 neophytes living in and around the mission proper. Mission San Diego was the
southern anchor in California of the historic mission trail El Camino Real. Both the Presidio and the Mission are National Historic Landmarks.
</item 84>

<item 85>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 85>

<item 86>
Mission San Juan Capistrano (Texas)
Mission San Juan Capistrano (originally christened in 1716 as "La Misión San José de los Nazonis" and located in East Texas) was founded in 1731 by Spanish
Catholics of the Franciscan Order, on the eastern banks of the San Antonio River in present-day San Antonio, Texas. The new settlement (part of a chain of
Spanish missions) was named for a 15th-century theologian and warrior priest who resided in the Abruzzo region of Italy. The mission San Juan was named after
Saint John of Capestrano.
</item 86>

<item 87>
Southern California
Los Angeles (at 3.7 million people) and San Diego (at 1.3 million people), both in southern California, are the two largest cities in all of California (and two
of the eight largest cities in the United States). In southern California there are also twelve cities with more than 200,000 residents and 34 cities over
100,000 in population. Many of southern California's most developed cities lie along or in close proximity to the coast, with the exception of San Bernardino
and Riverside.
</item 87>

<item 88>
Nicholas Carriger Estate
The Nicholas Carriger Estate (16-acre) is a collection of buildings located in Sonoma, California, United States. The estate consists of three buildings: the
main house built in 1847, a small house, which is a replica of the main house, built in 1860, and a winery, built in 1875. The main house and the Little
Carriger house fall in the architectural Greek revival style. There also is a locally quarried "candy rock" stone small building next to the main house that may
have been used as an ice house. The everflowing Yulupa Spring, which supplied water to the houses and is still flowing, is a short walk along a hillside pathway
from the main house. In 1979 the estate was designated a California Historical Landmark, and in 2001, it was added to the National Register of Historic Places.
</item 88>

<item 89>
Solana, Florida
Solana is an unincorporated community and census-designated place (CDP) in Charlotte County, Florida, United States. The population was 742 at the 2010 census.
It is part of the Punta Gorda, Florida Metropolitan Statistical Area.
</item 89>

<item 90>
Mission San Carlos Borromeo de Carmelo
Mission San Carlos Borromeo de Carmelo The façade of the capilla (chapel) at Mission San Carlos Borromeo de Carmelo. Location in the Monterey Peninsula Location
3080 Rio Rd. Carmel - by - the - Sea, California, 93923 Coordinates 36 ° 32 ′ 34 ''N 121 ° 55 ′ 7'' W ﻿ / ﻿ 36.54278 ° N 121.91861 ° W ﻿ / 36.54278; - 121.91861
Coordinates: 36 ° 32 ′ 34 ''N 121 ° 55 ′ 7'' W ﻿ / ﻿ 36.54278 ° N 121.91861 ° W ﻿ / 36.54278; - 121.91861 Name as founded La Misión San Carlos Borromeo del Río
Carmelo English translation The Mission of Saint Charles Borromeo of the Carmel River Patron Saint Charles Borromeo Nickname (s) ``Father of the Alta California
Missions ''Founding date June 3,
</item 90>

<item 91>
Journey 2: The Mysterious Island
Vanessa Hudgens as Kailani Laguatan Gabato's daughter whom Sean falls in love with and who is part of the father - daughter tour guide team.
</item 91>

<item 92>
Upper Town, California
Upper Town is an unincorporated community in Mono County, California. It is located about northeast of Bridgeport, at an elevation of 8061 feet (2457 m).
</item 92>

<item 93>
Fremont Correctional Facility
Fremont Correctional Facility (FCF) is a state prison located in the East Canon prison complex in Fremont County, just east of Canon City, Colorado.
</item 93>

<item 94>
San Diego
As of the Census of 2010, there were 1,307,402 people living in the city of San Diego. That represents a population increase of just under 7% from the 1,223,400
people, 450,691 households, and 271,315 families reported in 2000. The estimated city population in 2009 was 1,306,300. The population density was 3,771.9
people per square mile (1,456.4/km2). The racial makeup of San Diego was 45.1% White, 6.7% African American, 0.6% Native American, 15.9% Asian (5.9% Filipino,
2.7% Chinese, 2.5% Vietnamese, 1.3% Indian, 1.0% Korean, 0.7% Japanese, 0.4% Laotian, 0.3% Cambodian, 0.1% Thai).
</item 94>

<item 95>
Southern California
Within southern California are two major cities, Los Angeles and San Diego, as well as three of the country's largest metropolitan areas. With a population of
3,792,621, Los Angeles is the most populous city in California and the second most populous in the United States. To the south and with a population of
1,307,402 is San Diego, the second most populous city in the state and the eighth most populous in the nation.
</item 95>

<item 96>
Refugio (SITEUR)
Refugio is a station on line 1 of the Guadalajara light rail system in the Guadalajara Metropolitan Area, Mexico. The station is located just north of the
Parish Church of Our Lady of Refuge (La Parroquia de Nuestra Señora del Refugio) on Del Federalismo between Joaquín Angulo and Herrera y Cairo streets in the
city centre.
</item 96>

<item 97>
San Juan, Puerto Rico
San Juan is located along the north - eastern coast of Puerto Rico. It lies south of the Atlantic Ocean; north of Caguas and Trujillo Alto; east of and
Guaynabo; and west of Carolina. The city occupies an area of 76.93 square miles (199.2 km), of which, 29.11 square miles (75.4 km) (37.83%) is water. San Juan's
main water bodies are San Juan Bay and two natural lagoons, the Condado and San José.
</item 97>

<item 98>
San Andreas (film)
On May 28, Will Yun Lee joined the cast to play Dr. Kim Park, the co-director of the Caltech Seismology Lab in the film. On June 11, Australian singer and
actress Kylie Minogue joined the film to play Gruffudd's sister.
</item 98>

<item 99>
San Miguel de Allende
San Miguel de Allende (Spanish pronunciation: (san mi'ɣel de a'ʎende)) is a city and municipality located in the far eastern part of the state of Guanajuato in
central Mexico. It is part of the macroregion of Bajío. It is 274 km (170 mi) from Mexico City, 86 km (53 mi) from Queretaro, and 97 km (60 mi) from the state
capital of Guanajuato. Historically, the town is important as being the birthplace of Mexican General Ignacio Allende, whose surname was added to the town's
name in 1826, as well as the first municipality declared independent of Spanish rule by the nascent insurgent army during the Mexican War of Independence. San
Miguel de Allende was also a critical epicenter during the historic Chichimeca War (1540 - 1590) where the Chichimeca Confederation defeated the Spanish Empire
in the initial colonization war. Today, the town is a proclaimed World Heritage Site, attracting thousands of tourists and new residents from abroad every year.
</item 99>
=== END ITEM id=cc70154d767d7cfe ===
