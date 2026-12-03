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

This file has 2 items.

=== ITEM id=a8d94d0e87d963ad ===
Gold sentences and facts:
Sentence 0: Chao Phraya Bodindecha (, , 1777–1849), personal name Sing Sinhaseni (), was one of the most prominent political and military figures of the early Bangkok Rattanakosin Kingdom. Bodindecha was both a top military general () and Chief Minister in charge of civilian affairs as the "Akkhra Maha Senabodi" () of the "Samuha Nayok" ) during the reign of King Rama III. He was known for putting down the Laotian Rebellion (1826–1828} (ปราบกบฎ) of Lord Anouvong of Vientiane (เจ้าอนุวงศ์ เวียงจันทน์) and for campaigns during the Siamese-Vietnamese Wars of 1831–1834 and 1841–1845.
  Fact 0.0: Chao Phraya Bodindecha lived from 1777 to 1849
  Fact 0.1: Chao Phraya Bodindecha's personal name was Sing Sinhaseni
  Fact 0.2: Chao Phraya Bodindecha was one of the most prominent political and military figures of the early Bangkok Rattanakosin Kingdom
  Fact 0.3: Bodindecha was a top military general
  Fact 0.4: Bodindecha was Chief Minister in charge of civilian affairs as the 'Akkhra Maha Senabodi' of the 'Samuha Nayok'
  Fact 0.5: Bodindecha held these civilian and military posts during the reign of King Rama III
  Fact 0.6: Bodindecha was known for putting down the Laotian Rebellion (1826–1828) of Lord Anouvong of Vientiane
  Fact 0.7: Bodindecha campaigned during the Siamese-Vietnamese Wars of 1831–1834
  Fact 0.8: Bodindecha campaigned during the Siamese-Vietnamese Wars of 1841–1845
Sentence 1: Bang Bon (Thai: บางบอน, pronounced [bāːŋ bɔ̄ːn]) is one of the 50 districts (khet) of Bangkok, Thailand. Its neighbours, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok, Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province, and Nong Khaem District of Bangkok.
  Fact 1.0: Bang Bon is one of the 50 districts (khet) of Bangkok, Thailand
  Fact 1.1: Bang Bon's neighbours, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok
  Fact 1.2: Bang Bon's neighbours include Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province
  Fact 1.3: Bang Bon's neighbours include Nong Khaem District of Bangkok
Sentence 2: Controversy arose during the making of the film due to 20th Century Fox's bulldozing and landscaping of the natural beach setting of Ko Phi Phi Leh to make it more ``paradise - like ''. The production altered some sand dunes and cleared some coconut trees and grass to widen the beach. Fox set aside a fund to reconstruct and return the beach to its natural state; however, lawsuits were filed by environmentalists who believed the damage to the ecosystem was permanent and restoration attempts had failed. Following shooting of the film, there was a clear flat area at one end of the beach that was created artificially with an odd layout of trees which was never rectified, and the entire area remained damaged from the original state until the tsunami of 2004.
  Fact 2.0: Controversy arose during the making of the film due to 20th Century Fox's bulldozing and landscaping of the natural beach setting of Ko Phi Phi Leh
  Fact 2.1: The bulldozing and landscaping was done to make the beach more 'paradise-like'
  Fact 2.2: The production altered some sand dunes on the beach
  Fact 2.3: The production cleared some coconut trees and grass to widen the beach
  Fact 2.4: Fox set aside a fund to reconstruct and return the beach to its natural state
  Fact 2.5: Lawsuits were filed by environmentalists
  Fact 2.6: The environmentalists who filed lawsuits believed the ecosystem damage was permanent
  Fact 2.7: The environmentalists who filed lawsuits believed restoration attempts had failed
  Fact 2.8: After shooting, a clear flat area was left at one end of the beach, created artificially with an odd layout of trees
  Fact 2.9: The artificial flat area was never rectified
  Fact 2.10: The entire area remained damaged from its original state until the tsunami of 2004

Retrieved items:
<item 1>
Sylvan Beach Union Chapel
Sylvan Beach Union Chapel is a historic interdenominational church building located at Sylvan Beach in Oneida County, New York. It opened on July 3, 1887 and
worship services have been held there every summer since then. The film "The Sterile Cuckoo" starring Liza Minnelli was shot in part at the church.
</item 1>

<item 2>
Garden City, South Carolina
Garden City, sometimes known as Garden City Beach, is a census-designated place (CDP) in Horry County, South Carolina, United States. The population was 9,209
at the 2010 census. Garden City Beach is located directly south of Surfside Beach. The developed part of the beach extends south beyond the limits of the Garden
City CDP, into Georgetown County, and ends on a peninsula at the mouth of Murrells Inlet.
</item 2>

<item 3>
Love and Death in a Hot Country
A Hot Country (published as Love and Death in a Hot Country in the US) was the last novel to be written by Shiva Naipaul and also his shortest in length. It was
published in 1983.
</item 3>

<item 4>
Grease (film)
The opening beach scene was shot at Malibu's Leo Carrillo State Beach, making explicit reference to From Here to Eternity. The exterior Rydell scenes, including
the basketball, baseball and track segments, were shot at Venice High School in Venice, California, while the Rydell interiors, including the high school dance,
were filmed at Huntington Park High School. The sleepover was shot at a private house in East Hollywood. The Paramount Pictures studio lot was the location of
the scenes that involve Frosty Palace and the musical numbers ``Greased Lightning ''and`` Beauty School Dropout''. The drive - in movie scenes were shot at the
Burbank Pickwick Drive - In (it was closed and torn down in 1989 and a shopping center took its place). The race was filmed at the Los Angeles River, between
the First and Seventh Street Bridges, where many other films have been shot. The final scene where the carnival took place used John Marshall High School. And
due to budget cuts a short scene was filmed at Hazard Park in Los Angeles.
</item 4>

<item 5>
Sundance Beach
Sundance Beach is a summer village in Alberta, Canada. It is located on the northern shore of Pigeon Lake. Mission Beach is a locality within the summer
village.
</item 5>

<item 6>
Isle of Normandy
Isle of Normandy or Normandy Island or Normandy Isles or Normandy Isle is a neighborhood of North Beach in the city of Miami Beach, Florida, United States. It
is located along the eastern shore of Biscayne Bay.
</item 6>

<item 7>
Morrumbene District
Morrumbene District is a district of Inhambane Province in south-east Mozambique. Its principal town is Morrumbene. The district is located at the east of the
province and borders with Massinga District in the north, Homoine District in the south, and with Funhalouro District in the west. In the east, the district is
bounded by the Indian Ocean. The area of the district is . In terms of the area, this is the biggest district of Inhambane Province. It has a population of
124,471 .
</item 7>

<item 8>
Balanak Bonihar O Pallavi
Balanak Bonihar O Pallavi ("The peasants on the banks of river Balan and Pallavi") is a short story collection, written by Dr Binod Bihari Verma, on the village
life of Mithila on the banks of the Kosi River and its tributaries.
</item 8>

<item 9>
Ex on the Beach (British series 9)
The ninth series of Ex on the Beach, a British television programme began on 15 August 2018, The series was confirmed at the end of the eighth series final
episode in May 2018. The cast members for this series were confirmed on 23 July 2018, and features former Made in Chelsea cast member Daisy Robins, as well as
The Valleys star Natalee Harris. The series was filmed in Tulum, Mexico at the luxury villa Playaakun. This series it was revealed that the exes would have more
power than ever before, as the ``Tablet of Terror ''continued to throw twists at them.
</item 9>

<item 10>
Dead Horse Bay
Dead Horse Bay is a small water body off Barren Island, between the Gerritsen Inlet and Rockaway Inlet in the New York City borough of Brooklyn.
</item 10>

<item 11>
Ocean Forest Country Club
Ocean Forest Country Club, also known as Ocean Forest Hotel and Country Club, is a historic country club and hotel located at Myrtle Beach in Horry County,
South Carolina. The club and hotel were designed by an influential New York architect, Raymond Hood (1881-1934) and is an unusual example of Classical Revival
architecture. Construction of the club began in 1926 and was completed in 1927. In addition to the hotel / club building, a 27-hole golf course was built in
association with the club. It was designed by Robert White, a golf course designer and future president of the Professional Golfers' Association of America. The
present 18-hole course dates to 1946.
</item 11>

<item 12>
Blue Hawaii
Presley arrived in Hawaii on March 18, 1961, to prepare for a charity concert that he was performing on March 25 to raise funds for the Arizona Memorial at
Pearl Harbor. He arrived at the recording studio on March 21 to start the recording of the film's soundtrack. Three weeks later, location filming had finished,
including scenes at Waikiki Beach, Diamond Head, Mount Tantalus, and Hanauma Bay, a volcanic crater that is open to the sea, near the bedroom community of
Hawaii Kai, a few miles away from Waikiki. Following location filming, the crew returned to the Paramount lot to finish other scenes for the film. Presley would
relax during filming by giving karate demonstrations with his friend and employee, Red West, which resulted in Presley's fingers becoming bruised and swollen.
Wallis warned the female stars of the film to avoid parties hosted by Presley because they were turning up for shooting looking tired.
</item 12>

<item 13>
Beach Head 2000
Beach Head 2000 is a first-person shooter game developed by Digital Fusion. It was originally released by WizardWorks for Microsoft Windows and MacSoft for Mac
OS as a "value-priced" release. A loose remake of the 1983 computer game "Beach Head", it shared a similar premise, as players defend a beach against attack
utilizing a variety of weapons. A version of the game was also produced for video arcades by Tsunami Visual Technologies, available in various motion simulation
cabinets and Digital Fusion continues to sell the Windows version as a download via its website.
</item 13>

<item 14>
The Beach (film)
Controversy arose during the making of the film due to 20th Century Fox's bulldozing and landscaping of the natural beach setting of Ko Phi Phi Leh to make it
more ``paradise - like ''. The production altered some sand dunes and cleared some coconut trees and grass to widen the beach. Fox set aside a fund to
reconstruct and return the beach to its natural state; however, lawsuits were filed by environmentalists who believed the damage to the ecosystem was permanent
and restoration attempts had failed. Following shooting of the film, there was a clear flat area at one end of the beach that was created artificially with an
odd layout of trees which was never rectified, and the entire area remained damaged from the original state until the tsunami of 2004.
</item 14>

<item 15>
The Beach (film)
The Beach is a 2000 English - language drama film directed by Danny Boyle and based on the 1996 novel of the same name by Alex Garland, which was adapted for
the film by John Hodge. The film stars Leonardo DiCaprio, Tilda Swinton, Virginie Ledoyen, Guillaume Canet, and Robert Carlyle. It was filmed on the Thai island
Koh Phi Phi.
</item 15>

<item 16>
Mike and Dave Need Wedding Dates
Principal photography began on May 25, 2015, and lasted through August 13, 2015. On June 2, the main cast began filming in Oahu, Hawaii. On June 3, Efron was
spotted filming. On June 11, Kendrick was spotted filming. On June 12, Efron and DeVine were filming on a Hawaiian beach. On June 15, Efron was on set with
DeVine. On June 16, more filming occurred involving the film's main characters.
</item 16>

<item 17>
Mexico Beach, Florida
Mexico Beach is a city in Bay County, Florida, United States. It is located southeast of Panama City. The population was 1,072 at the 2010 census. The community
was extensively damaged by Hurricane Michael on October 10, 2018. The Federal Emergency Management Agency (FEMA) declared the community "wiped out" in the
aftermath of the hurricane's devastating impact.
</item 17>

<item 18>
Sunbaker
Sunbaker is a 1937 black-and-white photograph by Australian modernist photographer Max Dupain, depicting the head and shoulders of a man lying on a beach, taken
from a low angle. The iconic photograph has been described as "quintessentially Australian", a "sort of icon of the Australian way of life". and "arguably the
most widely recognised of all Australian photographs."
</item 18>

<item 19>
Ex on the Beach (British series 7)
The seventh series of Ex on the Beach, a British television programme is expected to begin on 20 June 2017 on MTV. The series was confirmed on 26 February 2017.
The group of cast for this series include Geordie Shore stars Chloe Ferry and Marty McKenna, Love Island contestants Max Morley and Josh Ritchie, as well as
Beauty School Cop Outs cast member Savannah Kemplay. Star of series five David Hawley also featured in this series. Marty and Josh had also previously appeared
in the third and sixth series of the show respectively.
</item 19>

<item 20>
Port Blair
Port Blair (pronunciation (help info)) is the capital of the Andaman and Nicobar Islands, a union territory of India situated in the Bay of Bengal. It is also
the local administrative sub-division (tehsil) of the islands, the headquarters for the district of South Andaman, and is the territory's only notified town. It
houses the headquarters of the Andaman and Nicobar Police and the Andaman and Nicobar Command, the first integrated tri-command of the armed forces of India.
</item 20>

<item 21>
Bonogin, Queensland
Bonogin is a hinterland locality of City of Gold Coast in South East Queensland, Australia. According to the 2011 census it had a population of 4,182. It is on
the edge of the Gold Coast hinterland. It is about away from Brisbane.
</item 21>

<item 22>
God's House (film)
The film follows Norman H. Gershman, an American photographer as he travels to Albania, a mostly Muslim country, interviewing and photographing families who
rescued Jews during World War II. Along the way Gershman meets Rexhep Hoxha, a Muslim shopkeeper. Rexhep seeks to fulfill a promise made by his father to the
Jewish family they sheltered during Nazi occupation. With Gershman's help, Rexhep embarks on a journey across cultural and religious divides to return a set of
mysterious books written in Hebrew to the original owners. On his quest, Rexhep discovers the unknown story of his father’s astonishing act of bravery and
selflessness.
</item 22>

<item 23>
Banna (Battagram)
Banna is a town, and one of twenty union councils in Battagram District in the Khyber Pakhtunkhwa province of Pakistan.
</item 23>

<item 24>
Lost (TV series)
For example, scenes set in a Sydney Airport were filmed at the Hawaii Convention Center, while a World War II-era bunker was used as both an Iraqi Republican
Guard installation and a Dharma Initiative research station. Scenes set in Germany during the winter were filmed at the Bernice P. Bishop Museum, with crushed
ice scattered everywhere to create snow and Russian storeshop and automobile signs on the street. Several scenes in the Season 3 finale, "Through the Looking
Glass", were shot in Los Angeles, including a hospital set borrowed from Grey's Anatomy. Two scenes during season four were filmed in London because Alan Dale,
who portrays Widmore, was at the time performing in the musical Spamalot and was unable to travel to Hawaii. Extensive archives of filming locations are tracked
at a repository at the Lost Virtual Tour.
</item 24>

<item 25>
Isla Palenque
Isla Palenque is located off the western Pacific shore of Panama, near the border of Costa Rica, in the Gulf of Chiriquí. Isla Boca Brava is just to the north,
connected to Isla Palenque by a tombolo. The island is approximately , with of coastline and over of beaches. Most of the island is covered with mature tropical
forest; other ecosystems on the island include mangroves, lagoons, and littoral forest.
</item 25>

<item 26>
Beach Spike
Beach Spike ("Yit long kau oi jin" 熱浪球愛戰) is a 2011 Hong Kong film directed by Tony Tang. The film involves a female beach volleyball teams with martial arts
skills. It has a proposed cast of veteran actors Bolo Yeung and Ronald Cheng along with the female leads of Theresa Fu, Chrissie Chau, Phoenix Chou and Ankie
Beilke.
</item 26>

<item 27>
Beach City, Ohio
Beach City is a village in Stark County, Ohio, United States. The population was 1,033 at the 2010 census. It is part of the Canton-Massillon, OH Metropolitan
Statistical Area.
</item 27>

<item 28>
Saving Private Ryan
An elderly veteran visits the Normandy American Cemetery and Memorial with his family. Upon seeing one particular grave, he falls to his knees overcome with
emotion. The scene then shifts to the morning of June 6, 1944, as American soldiers land on Omaha Beach as part of the Normandy Invasion. They suffer heavy
losses in assaulting German defensive positions of artillery and machine guns raining down intense fire on the American forces. Captain John H. Miller of the
2nd Ranger Battalion assembles a group to penetrate the German defenses, leading to a breakout from the beach. Elsewhere on the beach, a dead soldier lies face
- down in the bloody surf; his pack is stenciled Ryan, S.
</item 28>

<item 29>
Kuramo Beach
Kuramo Beach is a sandy beach in Lagos, Nigeria, located at the south side of Victoria Island, just east of Bar Beach and south of the Kuramo Waters lagoon. It
was the location of numerous illegal shanties and cabins, some of them being used for music entertainment, bars and prostitution. In August 2012, a surge of the
Atlantic Ocean hit Kuramo Beach, destroying some of these shacks and killing 16 people. The next day government authorities evacuated the area, demolished the
remaining shacks and began to refill the sand.
</item 29>

<item 30>
Vero Beach, Florida
City of Vero Beach, Florida City Nickname (s): Hibiscus City Motto (s): Where the Tropics Begin Location in Indian River County and the state of Florida Vero
Beach Location in the United States Vero Beach Vero Beach (the US) Show map of Florida Show map of the US Show all Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿
27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿ 27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Country United States State
Florida County Indian River Settled 1870 Incorporated (Vero) 1919 Incorporated (Vero Beach) 1925 Government Type Commission - Manager Area City 13.34 sq mi
(34.56 km) Land 11.44 sq mi (29.63 km) Water 1.91 sq mi (4.93 km) 14.
</item 30>

<item 31>
The Big Chill (film)
The Big Chill is a 1983 American comedy - drama film directed by Lawrence Kasdan, starring Tom Berenger, Glenn Close, Jeff Goldblum, William Hurt, Kevin Kline,
Mary Kay Place, Meg Tilly, and JoBeth Williams. The plot focuses on a group of baby boomers who attended the University of Michigan, reuniting after 15 years
when their friend Alex commits suicide. Kevin Costner was cast as Alex, but all scenes showing his face were cut. It was filmed in Beaufort, South Carolina.
</item 31>

<item 32>
Amma Ariyan
Amma Ariyan (Malayalam: അമ്മ അറിയാന്, translation: "What i want my mother to know") is a 1986 Malayalam film directed by avant-garde filmmaker John Abraham. The
story revolves around the incidents following the death of a young Naxalite, upon whose death his friends travel to the village where his mother lives to inform
her of the death of her only son.
</item 32>

<item 33>
Muscle Beach Party
Muscle Beach Party (1964) is the second of seven beach party films produced by American International Pictures. It stars Frankie Avalon and Annette Funicello
and was directed by William Asher, who also directed four other films in this series.
</item 33>

<item 34>
East Redonda Island
East Redonda Island is a coastal island in British Columbia, Canada, part of the Discovery Islands archipelago. It lies just to the north of Desolation Sound
Marine Park, which is located off the north end of the Malaspina Peninsula at the mouth of Toba Inlet within Electoral Area C of the Strathcona Regional
District.
</item 34>

<item 35>
Kathmandu
The Bagmati River which flows through Kathmandu is considered a holy river both by Hindus and Buddhists, and many Hindu temples are located on the banks of this
river. The importance of the Bagmati also lies in the fact that Hindus are cremated on its banks, and Kirants are buried in the hills by its side. According to
the Nepali Hindu tradition, the dead body must be dipped three times into the Bagmati before cremation. The chief mourner (usually the first son) who lights the
funeral pyre must take a holy riverwater bath immediately after cremation. Many relatives who join the funeral procession also take bath in the Bagmati River or
sprinkle the holy water on their bodies at the end of cremation as the Bagmati is believed to purify people spiritually.
</item 35>

<item 36>
The Patriot (2000 film)
The film was shot entirely on location in South Carolina, including Charleston, Rock Hill -- for many of the battle scenes, and Lowrys -- for the farm of
Benjamin Martin, as well as nearby Fort Lawn. Other scenes were filmed at Mansfield Plantation, an antebellum rice plantation in Georgetown, Middleton Place in
Charleston, South Carolina, at the Cistern Yard on the campus of College of Charleston, and Hightower Hall and Homestead House at Brattonsville, South Carolina,
along with the grounds of the Brattonsville Plantation in McConnells, South Carolina. Producer Mark Gordon said the production team ``tried their best to be as
authentic as possible ''because`` the backdrop was serious history,'' giving attention to details in period dress. Producer Dean Devlin and the film's costume
designers examined actual Revolutionary War uniforms at the Smithsonian Institution prior to shooting.
</item 36>

<item 37>
Snoma Finnish Cemetery
The Snoma Finnish Cemetery is a cemetery located about 3.5 miles southeast of Fruitdale, in Butte County, South Dakota, United States. In 1885, a small Finnish
community called Snoma was founded nearby, and the residents built the cemetery. It was added to the National Register of Historical Places on November 13,
1985.
</item 37>

<item 38>
Marichjhanpi
Marichjhanpi is an island set in the mangrove forests of the Sundarbans in West Bengal, India. It is mostly remembered today for the incident in 1979 when the
newly elected Communist Party of India (Marxist) government of West Bengal forcibly evicted thousands of Bengali refugees who had settled on the island. The
government's actions resulted in the deaths of many refugees; although the exact number is unknown, researchers believe that at least several hundred people
died from police brutality, disease and starvation. The Marichjhanpi massacre forms the backdrop of Amitav Ghosh's novel, "The Hungry Tide."
</item 38>

<item 39>
Bodindecha
Chao Phraya Bodindecha (, , 1777–1849), personal name Sing Sinhaseni (), was one of the most prominent political and military figures of the early Bangkok
Rattanakosin Kingdom. Bodindecha was both a top military general () and Chief Minister in charge of civilian affairs as the "Akkhra Maha Senabodi" () of the
"Samuha Nayok" ) during the reign of King Rama III. He was known for putting down the Laotian Rebellion (1826–1828} (ปราบกบฎ) of Lord Anouvong of Vientiane
(เจ้าอนุวงศ์ เวียงจันทน์) and for campaigns during the Siamese-Vietnamese Wars of 1831–1834 and 1841–1845.
</item 39>

<item 40>
Ex on the Beach (British series 8)
The eighth series of Ex on the Beach, a British television programme was confirmed in August 2017 after it was reported that Geordie Shore cast member Marnie
Simpson had joined the show. With this it was announced that filming for the series had already begun.
</item 40>

<item 41>
Na Khaulom
Na Khaulom or Ban Na Khaulom is a village in Bolikhamsai Province, in western Laos. It lies in Paksan District, to the east by road from Nong Boua and Paksan
near the border with Thailand.Na Khaulom is the eastern point of the road leading out of Paksan. At Na Khaulom the road splits north-south. The small town of
Borikham lies to the north.
</item 41>

<item 42>
Woodland Beach, Delaware
Woodland Beach is an unincorporated community in Kent County, Delaware, United States. Woodland Beach is along the Delaware Bay east of Smyrna at the eastern
terminus of Delaware Route 6. The Woodland Beach Wildlife Area is located in Woodland Beach.
</item 42>

<item 43>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 43>

<item 44>
Bhoodan movement
The Bhoodan Movement or $6 - Land Gift Movement, was a voluntary land reform movement in India, started by Acharya Vinoba Bhave in 1951 at Pochampally village
in Telangana which is now known as Bhoodan Pochampally.
</item 44>

<item 45>
Haringhata (community development block)
Haringhata is a community development block that forms an administrative division in Kalyani subdivision of Nadia district in the Indian state of West Bengal.
</item 45>

<item 46>
Sunset Beach, Oregon
Sunset Beach is a small unincorporated community located between the cities of Seaside and Warrenton in Clatsop County, Oregon, United States. Sunset Beach is
located between U.S. Route 101, Neacoxie Lake and the Pacific Ocean. It serves as the northernmost access to the resort community of Surf Pines, and provides
motor vehicle beach access. The "Fort to Sea Trail", which follows the route used by the Lewis and Clark Expedition when hiking from Fort Clatsop to the Pacific
Ocean, ends at the beach access. A beach of the same name is west of the community.
</item 46>

<item 47>
Devil's Highway (film)
Devil's Highway is a 2005 American horror film directed by Fabien Pruvot, written by Jennifer Farrell, and starring Shane Brolly, Robert Miano, Al Sapienza, and
Natassia Malthe as passengers on a bus who are targeted by a demon.
</item 47>

<item 48>
Devara Naadalli
Devara Naadalli (, "In God's Own Country") is a 2016 Indian Kannada language political thriller film written and directed by B. Suresha, inspired by an article
that appeared on "The Times of India" in 1998, of an incident that occurred in a town in coastal Karnataka. It features an ensemble cast of Prakash Raj, Achyuth
Kumar, Mandya Ramesh and Sihi Kahi Chandru.
</item 48>

<item 49>
Orange Bay
Orange Bay is the name of two small bays in Jamaica. One is located at in the parish of Westmoreland, to the north of the resort town of Negril. The other is at
in the east, in the parish of Portland, 15 miles west of the capital, Port Antonio. Here the name is shared by a small village on the shore of the bay.
</item 49>

<item 50>
Bakke Mountain
Bakke Mountain is a summit located in the town of Florida, Massachusetts. It was named for Master Sergeant Roald Bakke, who died in the collapse of Texas Tower
4. The mountain is the scene of wildlife and forest conservation efforts and serves as one of the primary sites of the Hoosac Wind Project. The Bakke Mountain
Wind Farm is a proposed alternative energy wind plant located on the mountain.
</item 50>

<item 51>
Shakespeare Wallah
Shakespeare Wallah is a 1965 Merchant Ivory Productions film. The story and screenplay are by Ruth Prawer Jhabvala, about a travelling family theatre troupe of
English actors in India, who perform Shakespeare plays in towns across India, amidst a dwindling demand for their work and the rise of Bollywood. Madhur Jaffrey
won the Silver Bear for Best Actress at the 15th Berlin International Film Festival for her performance. The music was composed by Satyajit Ray.
</item 51>

<item 52>
Whihala Beach County Park
Whihala Beach County Park is a park in Whiting, Indiana, United States, located at 1561 Park Rd. It is a public beach with available life guards. The beach was
previously named Whiting Beach.
</item 52>

<item 53>
Places in the Heart
Places in the Heart is a 1984 American drama film written and directed by Robert Benton about a U.S. Depression-era Texas widow who tries to save the family
farm with the help of a blind white man and a poor black man. The film stars Sally Field, Lindsay Crouse, Ed Harris, Ray Baker, Amy Madigan, John Malkovich,
Danny Glover, Jerry Haynes and Terry O'Quinn. It was filmed in Waxahachie, Texas on Jack Davis' farm. Field won the Academy Award for Best Actress for her
performance.
</item 53>

<item 54>
Love Around
"Love Around" was filmed entirely on location in Taiwan. Asia FM 92.7, the radio station depicted in the drama is an actual free to air radio station in Taiwan
with its headquarters and broadcasting station in Taoyuan City, Taoyuan County. The building and set used in the drama to depict the radio station is actually
an office building located at 257 Xinhu 2nd Rd., Neihu District, Taipei City, which is only a few blocks from Sanlih's broadcasting headquarters in the Neihu
District of Taipei. The resort that Zhou Zhen owns is the former "Leo Ocean Resort" now called "EHR Hotels & Resorts Yilan", located in Yilan County. The homes
of both main lead characters are located in the newly developed area of Danshui District New Taipei City.
</item 54>

<item 55>
Bodil Udsen
She was a student at the Rysensteen Gymnasium in Copenhagen in 1944 and entered film in 1955. She also worked extensively in Danish theatre and appeared in the
Danish TV series Huset på Christianshavn as Emma from 1970 to 1977.
</item 55>

<item 56>
South Beach, Florida
South Beach is a census-designated place (CDP) on Orchid Island in Indian River County, Florida, United States. The population was 3,501 at the 2010 census. It
is ranked tenth in Florida locations by per capita income as of 2010.
</item 56>

<item 57>
Ban Hinlat
Ban Hinlat is a fishing village in Mounlapamok District, Champasak Province, in southern Laos. It is located near the border with Cambodia.
</item 57>

<item 58>
Deepwater Horizon (film)
On August 19, 2014, casting began, with actor Mark Wahlberg added in the lead role of the film. Wahlberg plays Mike Williams, a real - life electronics
technician on the Deepwater Horizon oil rig. On March 18, 2015, Gina Rodriguez was set to play a woman named Andrea Fleytas, who was on the bridge on board the
Deepwater Horizon at the time of the blowout, and frantically tried to contact the Coast Guard. On April 10, 2015, Deadline reported that Dylan O'Brien was in
talks to play Caleb Holloway. Kurt Russell joined the film on the same day O'Brien was in talks. Soon after, John Malkovich was confirmed cast, as a BP
representative who fatally underestimates the dangers of working on the rig. Kate Hudson was announced as a cast member in May, 2015, and playing the wife of
Wahlberg's character; her role will be her first on - screen pairing with Russell, her stepfather, although they shared no dialogue in the film.
</item 58>

<item 59>
Animal's People
"Try to imagine for a moment what it must be like to be the people of Bhopal who have lived for twenty plus years watching family and friends die, descend into
madness or give birth to stillborn babies. "Animal's People", the latest offering from Indian author Indra Sinha available from Simon & Schuster Canada, does
just that."
</item 59>

<item 60>
Dillon Beach, California
Dillon Beach is a census-designated place (CDP) in Marin County, California, United States. Dillon Beach is located west of Tomales, at an elevation of 89 feet
(27 m). The population was 283 at the 2010 census. Dillon Beach was named after the founder, George Dillon, who settled there in 1858. The area includes a
public access beach, as well as a private beach resort, the only private beach in California.
</item 60>

<item 61>
Lost (TV series)
Lost was filmed on Panavision 35 mm cameras almost entirely on the Hawaiian island of Oahu given the easily accessible, wide diversity of filming locations. The
original island scenes for the pilot were filmed at Mokulē'ia Beach, near the northwest tip of the island. Later beach scenes take place in secluded spots of
the famous North Shore. Cave scenes in the first season were filmed on a sound stage built at a Xerox parts warehouse, which had been empty since an employee
mass shooting took place there in 1999.  In 2006, the sound-stage and production offices moved to the Hawaii Film Office-operated Hawaii Film Studio, where the
sets depicting Season 2's "Swan Station" and Season 3's "Hydra Station" interiors were built.Various urban areas in and around Honolulu are used as stand-ins
for locations around the world, including California, New York, Iowa, Miami, South Korea, Iraq, Nigeria, United Kingdom, Paris, Thailand, Berlin, Maldives, and
Australia.
</item 61>

<item 62>
Behala College
Behala College, established in 1963, is an undergraduate college in Kolkata, West Bengal, India. It is affiliated with the University of Calcutta.
</item 62>

<item 63>
Sand, Hedmark
Sand is the administrative centre of Nord-Odal municipality, Norway. It is located at between two lakes; Råsen and the northwestern arm of Storsjøen. Its
population (SSB 2012) is 1019.
</item 63>

<item 64>
The Choice (2016 film)
Principal photography on the film began on October 13, 2014, in Wilmington, North Carolina, and lasted through November 21. For the first three days, the crew
and extras filmed at the Dockside Restaurant & Bar and Bridge Tender Marina along with actors, near Wrightsville Beach. On October 20, filming was taking place
at Hanover Seaside Club in Wrightsville Beach. The production later moved to downtown Wilmington, where filming took place in a house.
</item 64>

<item 65>
Corona del Mar State Beach
Corona del Mar State Beach (Spanish for the Crown of the Sea) is a protected beach in the state park system of California, United States. It is located in
Corona del Mar, Newport Beach, and operated by the city of Newport Beach. The park was established in 1947.
</item 65>

<item 66>
Planet of the Apes (1968 film)
Filming began on May 21, 1967, and ended on August 10, 1967. Most of the early scenes of a desert - like terrain were shot in northern Arizona near the Grand
Canyon, the Colorado River, Lake Powell, Glen Canyon and other locations near Page, Arizona Most scenes of the ape village, interiors and exteriors, were filmed
on the Fox Ranch in Malibu Creek State Park, northwest of Los Angeles, essentially the backlot of 20th Century Fox. The concluding beach scenes were filmed on a
stretch of California seacoast between Malibu and Oxnard with cliffs that towered 130 feet above the shore. Reaching the beach on foot was virtually impossible,
so cast, crew, film equipment, and even horses had to be lowered in by helicopter. The home movies of Roddy McDowall (on YouTube) show makeup, the Ape Village
set and the beach site / set - a wooden ramp was built around the point from Westward Beach to Pirates Cove for access to the beach set.
</item 66>

<item 67>
Saint Barthélemy
Among the notable structures in the town are the three forts built by the Swedes for defense purposes. One of these forts, known as Fort Oscar (formerly Gustav
Adolph), which overlooks the sea is located on the far side of La Pointe. However, the ruins have been replaced by a modern military building which now houses
the local gendarmerie. The other fort known as Fort Karl now presents a very few ruins. The third fort built by the Swedes is the Fort Gustav, which is also
seen in ruins strewn around the weather station and the Light House. The fort built in 1787 over a hill slope has ruins of ramparts, guardhouse, munitions
depot, wood-burning oven and so forth.
</item 67>

<item 68>
Mortu Nega
Mortu Nega (English: "Death Denied" or "Those Whom Death Refused") is a 1988 historic film by Flora Gomes, a director from Guinea-Bissau. "Mortu Nega" was
Gomes' first feature-length film. This is the first docufiction, more precisely the first ethnofiction, from his country that shows, in an expressive and
touching way, the experiences of the Guinea-Bissau War of Independence. This film blends contemporary history with mythology, in this case African mythology.
"Mortu Nega" was the first film produced in independent Guinea-Bissau. Its world premiere was at the Venice Film Festival on August 29, 1988.
</item 68>

<item 69>
Hanthane Kathawa
Hanthane Kathawa (Sinhalese language word means "Story of Hanthana") is a 1969 film based on a love story of university students of Sri Lanka. It was directed
by famous Sri Lankan film director Sugathapala Senerath Yapa and screened on August 1, 1968. This film also remarks the cinema debut of famous actor Vijaya
Kumaratunga.
</item 69>

<item 70>
Dhanushkodi Tirtham
Dhanushkodi Tirtham is one of the Tirthas in the island of Rameswaram, Tamil Nadu, India. This is located beside the ghost town of Dhanushkodi at the
easternmost tip of Rameswaram Island. Rama used his bow's (Dhanush) end (Kodi) to break the bridge - Adam's Bridge (hence the name). This bridge was used for
his army to cross over to Lanka for the victorious war against Ravana.
</item 70>

<item 71>
Ramananda College
Ramananda College is an institution of higher education situated at Bishnupur, Bankura district, in the state of West Bengal, India. It is the only
co-educational degree college at the headquarters of Bishnupur subdivision.
</item 71>

<item 72>
Bethania, Queensland
Bethania is a suburb of Logan City, Queensland, Australia. It is situated on the main Beenleigh railway line and lies south of the Logan River. The lower lying
areas near the river occasionally suffer floods.
</item 72>

<item 73>
Bourne (film series)
Film U.S. release date Director Screenwriter (s) Story by Producer (s) The Bourne Identity June 14, 2002 (2002 - 06 - 14) Doug Liman Tony Gilroy and William
Blake Herron Doug Liman, Patrick Crowley and Richard N. Gladstein The Bourne Supremacy July 23, 2004 (2004 - 07 - 23) Paul Greengrass Tony Gilroy Frank
Marshall, Patrick Crowley and Paul L. Sandberg The Bourne Ultimatum August 3, 2007 (2007 - 08 - 03) Tony Gilroy, Scott Z. Burns and George Nolfi Tony Gilroy The
Bourne Legacy August 10, 2012 (2012 - 08 - 10) Tony Gilroy Tony Gilroy and Dan Gilroy Frank Marshall, Patrick Crowley, Jeffrey M. Weiner and Ben Smith Jason
Bourne July 29, 2016 (2016 - 07 - 29) Paul Greengrass Paul Greengrass and Christopher Rouse Matt Damon, Paul Greengrass, Gregory Goodman, Frank Marshall,
Jeffrey M. Weiner and Ben Smith
</item 73>

<item 74>
Snow White and the Huntsman
Principal photography took place in the United Kingdom. The beach scenes were predominantly filmed in Pembrokeshire, on the Marloes Sands beach near the village
of Marloes between September 26 and 29, 2011. Though the beach was not closed to the public during filming, as filming progressed, certain parts were advised to
be off limits. A computer - generated castle was set on nearby Gateholm island. A field above the beach was used for production purposes, and a special wooden
ramp was built for vehicles and horses to access the beach. The film used academic consultants from the University of Chichester and the University of Oxford
for back - up research on fairy tales and medieval battles. The English band Florence and the Machine recorded ``Breath of Life ''exclusively for the film,
which was reportedly inspired by Theron's character Queen Ravenna.
</item 74>

<item 75>
Clifford the Big Red Dog (TV series)
The TV series takes place in the fictional island of Birdwell Island, where Clifford lives. The name is inspired by Norman Bridwell, the author of the books,
but is spelled different. It is in Vermont.
</item 75>

<item 76>
Madhusudan Mancha
Madhusudan Mancha is an auditorium in Dhakuria, Kolkata, West Bengal, India. It is named after Bengali poet Michael Madhusudan Dutt. This is controlled and
managed by the Information and Cultural Affairs Department, Government of West Bengal. This auditorium is regularly used for theatres. This auditorium is
inaugurated on 12 October 1995 by Jyoti Basu, Chief Minister of West Bengal at that time.
</item 76>

<item 77>
Sabaka
Sabaka is a 1954 American adventure film written, directed and co-produced by Frank Ferrin that was shot on location in India. Ferrin also produced and directed
the television show "Andy's Gang" where Nino Marcel as Gunga Ram's series of Indian adventures appeared on the show. The film was originally released as The
Hindu in 1953.
</item 77>

<item 78>
Black God, White Devil
Black God, White Devil (; literally, God and the Devil in the Land of the Sun) is a 1964 Brazilian film directed and written by Glauber Rocha. The film stars
Othon Bastos, Maurício do Valle, Yoná Magalhães, and Geraldo Del Rey. It belongs to the Cinema Novo movement, addressing the socio-political problems of 1960s
Brazil. The film was released on DVD in North America for the first time by Koch-Lorber Films.
</item 78>

<item 79>
Tallebudgera Creek Dam
The Tallebudgera Creek Dam, or colloquially Tally Dam, is a decommissioned embankment dam across the upper reaches of the Tallebudgera Creek, located in the
South East region of Queensland, Australia. The initial purpose of the dam from its establishment until its decommissioning during the 1970s was for the supply
of potable water to the Gold Coast region. There is no public access to the dam.
</item 79>

<item 80>
Poplar Beach Resort Water Aerodrome
Poplar Beach Resort Water Aerodrome, , was located adjacent to Poplar Beach, British Columbia, Canada. The airport was listed as abandoned in the 15 March 2007
Canada Flight Supplement.
</item 80>

<item 81>
Kokkuthoduvai
Kokkuthoduvai or Kokkuththoduvai (pronounced Kokkuth-thodu-vai) is a Town in the Mullaitivu District, Sri Lanka. Some say it translates to
'a-place-where-you-can-touch-the-Egret'. It is located about 30 km South-east of the District capital Mullaitivu. It is a coastal town, located next to Kokkilai
lagoon.
</item 81>

<item 82>
Jumeirah Beach
Jumeira Beach is a white sand beach that is located and named after the Jumeirah district of Dubai, on the coast of the Persian Gulf. It stretches along the
coast south of the city's historic district to the junction with The Palm Jumeirah and terminates between the southern end of the Jumeirah Beach Residence
(adjacent to the Dubai Marina district) and the port facilities at Jebel Ali.
</item 82>

<item 83>
Death Mills
Death Mills (or Die Todesmühlen) is a 1945 American film directed by Billy Wilder and produced by the United States Department of War. The film was intended for
German audiences to educate them about the atrocities committed by the Nazi regime. For the German version, "Die Todesmühlen", Hanus Burger is credited as the
writer and director, while Wilder supervised the editing. Wilder is credited with directing the English-language version.
</item 83>

<item 84>
Saving Private Ryan
In the present day, an elderly veteran visits the Normandy American Cemetery and Memorial with his family. Upon seeing one particular grave, he falls to his
knees overcome with emotion. The scene then shifts to the morning of June 6, 1944, as American soldiers land on Omaha Beach as part of the Normandy Invasion.
They suffer heavy losses in assaulting German positions defended by artillery and machine guns. Captain John H. Miller of the 2nd Ranger Battalion assembles a
group to penetrate the German defenses, leading to a breakout from the beach. Elsewhere on the beach, a dead soldier is face down in the bloody surf; his pack
is stenciled Ryan, S.
</item 84>

<item 85>
Woman on the Beach
Woman on the Beach is the seventh feature film by South Korean director Hong Sang-soo, and was released in 2006.
</item 85>

<item 86>
Gone Baby Gone
Casey Affleck -- Patrick Kenzie Michelle Monaghan -- Angie Gennaro Morgan Freeman -- Captain Jack Doyle Ed Harris -- Detective Sergeant Remy Bressant John
Ashton -- Detective Nick Poole Amy Ryan -- Helene McCready Madeline O'Brien -- Amanda McCready Amy Madigan -- Beatrice ``Bea ''McCready Titus Welliver -- Lionel
McCready Slaine -- Bubba Rogowski Edi Gathegi -- Cheese Mark Margolis -- Leon Trett Michael K. Williams -- Devin Jill Quigg -- Dottie
</item 86>

<item 87>
Bergen, North Holland
Bergen () is a municipality and a town in the Netherlands, in the province of North Holland. Its North Sea beaches make it a popular destination for tourists.
In 2001, the municipality was formed from a merger of the former municipalities of Egmond, Schoorl, and the smaller community of Bergen proper that had existed
since 1811.
</item 87>

<item 88>
The Beaches of Agnès
The Beaches of Agnès () is a 2008 French documentary film directed by Agnès Varda. The film is an autobiographical essay where Varda revisits places from her
past, reminisces about life and celebrates her 80th birthday on camera. Varda said it would most likely be her last film, but released the documentary Faces
Places a decade later.
</item 88>

<item 89>
Planet of the Apes (1968 film)
The remains of the Statue of Liberty were shot in a secluded cove on the far eastern end of Westward Beach, between Zuma Beach and Point Dume in Malibu. As
noted in the documentary Behind the Planet of the Apes, the special effect shot of the half - buried statue was achieved by seamlessly blending a matte painting
with existing cliffs. The shot looking down at Taylor was done from a 70 - foot scaffold, angled over a 1 / 2 - scale papier - mache model of the Statue. The
actors in Planet of the Apes were so affected by their roles and wardrobe that, when not shooting, they automatically segregated themselves with the species
they were portraying.
</item 89>

<item 90>
Moonraker (film)
At the Rio de Janeiro location, many months later, Roger Moore arrived several days later than scheduled for shooting due to recurrent health problems and an
attack of kidney stones that he had suffered while in France. After arriving in Rio de Janeiro, Moore was immediately whisked off the plane and went straight to
hair and make - up work, before reboarding the plane, to film the sequence with him arriving as James Bond in the film. Sugarloaf Mountain was a prominent
location in the film, and during filming of the cable car sequence in which Bond and Goodhead are attacked by Jaws during mid-air transportation high above Rio
de Janeiro, the stuntman Richard Graydon slipped and narrowly avoided falling to his death. For the scene in which Jaws bites into the steel tramway cable with
his teeth, the cable was actually made of liquorice, although Richard Kiel was still required to use his steel dentures.
</item 90>

<item 91>
Theebine railway station
Theebine railway station (formerly Kilkivan Junction) is a closed railway station on the North Coast railway line of Queensland, Australia at Theebine. Slightly
south of the railway station is the junction between the main North Coast line and the Kingaroy branch, which continues into west Queensland. It is also the
junction for the Dickabram line.
</item 91>

<item 92>
Gone with the Wind (film)
Cinematographer Lee Garmes began the production, but on March 11, 1939 -- after a month of shooting footage that Selznick and his associates regarded as ``too
dark ''-- was replaced with Ernest Haller, working with Technicolor cinematographer Ray Rennahan. Garmes completed the first third of the film -- mostly
everything prior to Melanie having the baby -- but did not receive a credit. Most of the filming was done on`` the back forty'' of Selznick International with
all the location scenes being photographed in California, mostly in Los Angeles County or neighboring Ventura County. Tara, the fictional Southern plantation
house, existed only as a plywood and papier - mâché facade built on the Selznick studio lot. For the burning of Atlanta, new false facades were built in front
of the Selznick backlot's many old abandoned sets, and Selznick himself operated the controls for the explosives that burned them down. Sources at the time put
the estimated production costs at $3.85 million, making it the second most expensive film made up to that point, with only Ben - Hur (1925) having cost more.
</item 92>

<item 93>
Woorim, Queensland
Woorim is a suburb of the Moreton Bay Region in Queensland, Australia on the eastern, or ocean, side of Bribie Island, adjacent to the Pacific Ocean. In the ,
the suburb recorded a population of 1,765 persons, with a median age of 53 years.
</item 93>

<item 94>
Budge Budge College
Budge Budge College, established in 1971, is an undergraduate college in Budge Budge, West Bengal, India. It is affiliated with the University of Calcutta.
</item 94>

<item 95>
A River Runs Through It (film)
Soon after the fishing excursion, Norman is again contacted by the police. They tell him that Paul has been found beaten to death in an alley, and that all the
bones in his right hand have also been broken. Norman goes home and tells his parents the sad news. The story then jumps ahead a few years to a sermon being
given by John with Mrs. Maclean, Norman, Jessie and their two children in attendance. The narrator mentions that John dies soon after this sermon. The last
scene is of Norman as an old man, back in the Montana river where he used to fish with his family many years before. He mentions that nearly everyone from his
youth is dead, including Jessie, and that he is haunted by waters.
</item 95>

<item 96>
Fatal Bond
Fatal Bond is a 1991 Australian erotic thriller film, directed by Vince Monton, starring Linda Blair and Jerome Ehlers. It was filmed in the Northern Beaches
area of Sydney, Australia, including Narrabeen Caravan Park.
</item 96>

<item 97>
Ex on the Beach (British TV series)
The seventh series of the show began on 20 June 2017. This series was filmed on location on the island of Bali in Indonesia. The series was confirmed on 26
February 2017. The cast members for the series were confirmed on 23 May 2017 which include Geordie Shore stars Chloe Ferry and Marty McKenna, Love Island
contestants Max Morley and Josh Ritchie, as well as Beauty School Cop Outs cast member Savannah Kemplay. Marty and Josh had previously appeared in the third and
sixth series of the show respectively.
</item 97>

<item 98>
Apur Panchali
Apur Panchali is a 2013 Bengali film directed by Kaushik Ganguly and produced by Shree Venkatesh Films. It is based on the life of Subir Banerjee, the actor who
played Apu in "Pather Panchali" (1955), the first film of Satyajit Ray's Apu trilogy. Director Kaushik Ganguly won the award of best director for "Apur
Panchali" in the 44th International Film Festival of India (IFFI) in November 2013. The director mentioned in an interview that he found similarities between
certain parts of the life of Subir Banerjee and the iconic character Apu. The film uses several minutes of footage from "Pather Panchali" in its narrative.
</item 98>

<item 99>
Edisto Beach State Park
Edisto Beach State Park is located on the coast of South Carolina, 50 miles south of Charleston, near the town of Edisto Beach in Colleton County.
</item 99>

<item 100>
Malabar Battery
Malabar Battery was a coastal defence battery built in 1943 during World War II at Malabar Headland, Malabar, New South Wales, Australia. The battery is also
known as "Boora Point Battery".
</item 100>
=== END ITEM id=a8d94d0e87d963ad ===

=== ITEM id=a6eeab0a09575390 ===
Gold sentences and facts:
Sentence 0: Alcohol may be sold between the hours of 5am and 1am each day of the week. On New Year's Day, alcohol may be sold until 2 a.m.
  Fact 0.0: Alcohol may be sold between 5am and 1am each day of the week.
  Fact 0.1: On New Year's Day, alcohol may be sold until 2 a.m.
Sentence 1: The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood. The book was originally published in 1985. Set in a near - future New England, in a totalitarian, Christian theonomy that has overthrown the United States government. The novel focuses on the journey of the handmaid Offred. Her name derives from the possessive form ``of Fred ''; handmaids are forbidden to use their birth names and must echo the male, or master, for whom they serve.
  Fact 1.0: The Handmaid's Tale is a dystopian novel.
  Fact 1.1: The Handmaid's Tale is written by Canadian author Margaret Atwood.
  Fact 1.2: The Handmaid's Tale was originally published in 1985.
  Fact 1.3: The Handmaid's Tale is set in a near-future New England.
  Fact 1.4: The Handmaid's Tale is set in a totalitarian, Christian theonomy that has overthrown the United States government.
  Fact 1.5: The Handmaid's Tale focuses on the journey of the handmaid Offred.
  Fact 1.6: The name Offred derives from the possessive form 'of Fred'.
  Fact 1.7: Handmaids are forbidden to use their birth names.
  Fact 1.8: Handmaids must echo the male, or master, for whom they serve.
Sentence 2: The states of New England have a combined area of 71,991.8 square miles (186,458 km), making the region slightly larger than the state of Washington and larger than England. Maine alone constitutes nearly one - half of the total area of New England, yet is only the 39th - largest state, slightly smaller than Indiana. The remaining states are among the smallest in the U.S., including the smallest state -- Rhode Island.
  Fact 2.0: The states of New England have a combined area of 71,991.8 square miles (186,458 km).
  Fact 2.1: New England is slightly larger than the state of Washington.
  Fact 2.2: New England is larger than England.
  Fact 2.3: Maine alone constitutes nearly one-half of the total area of New England.
  Fact 2.4: Maine is only the 39th-largest state.
  Fact 2.5: Maine is slightly smaller than Indiana.
  Fact 2.6: The remaining New England states are among the smallest in the U.S.
  Fact 2.7: Rhode Island is the smallest state.

Retrieved items:
<item 1>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood, originally published in 1985. It is set in a near - future New England, in a
totalitarian state resembling a theonomy, which has overthrown the United States government. The novel focuses on the journey of the handmaid Offred. Her name
derives from the possessive form ``of Fred ''; handmaids are forbidden to use their birth names and must echo the male, or master, whom they serve.
</item 1>

<item 2>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood. The book was originally published in 1985. Set in a near - future New England, in a
totalitarian, Christian theonomy that has overthrown the United States government. The novel focuses on the journey of the handmaid Offred. Her name derives
from the possessive form ``of Fred ''; handmaids are forbidden to use their birth names and must echo the male, or master, whom they serve.
</item 2>

<item 3>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood. The book was originally published in 1985. Set in a near - future New England, in a
totalitarian, Christian theonomy that has overthrown the United States government. The novel is based around the journey of the handmaid Offred, an emphasis on
the possessive form ``of Fred, ''as handmaids are forbidden to use their birth names and must echo the male, or master, for whom they serve.
</item 3>

<item 4>
The Handmaid's Tale (TV series)
In the near future, fertility rates collapse as a result of sexually transmitted diseases and environmental pollution. With this chaos in place, the
totalitarian, Christian theonomic government of ``Gilead ''establishes rule in the former United States in the aftermath of a civil war. Society is organized by
power - hungry leaders along a new, militarized, hierarchical regime of fanaticism and newly created social classes, in which women are brutally subjugated, and
by law are not allowed to work, own property, handle money, or read. Worldwide infertility has resulted in the conscription of the few remaining fertile women
in Gilead, called handmaids, according to an`` extremist interpretation'' of a Biblical account. They are assigned to the homes of the ruling elite, where they
must submit to ritualized rape with their male masters in order to become pregnant and bear children for those men and their wives.
</item 4>

<item 5>
The Handmaid's Tale
The Handmaid's Tale is set in the Republic of Gilead, a theonomic military dictatorship formed within the borders of what was formerly the United States of
America.
</item 5>

<item 6>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood. The book was originally published in 1985. Set in a near - future New England, in a
totalitarian, Christian theonomy that has overthrown the United States government. The novel focuses on the journey of the handmaid Offred. Her name derives
from the possessive form ``of Fred ''; handmaids are forbidden to use their birth names and must echo the male, or master, for whom they serve.
</item 6>

<item 7>
The Handmaid's Tale (TV series)
June Osborne, renamed Offred (Elisabeth Moss), is the Handmaid assigned to the home of the Gileadan Commander Fred Waterford (Joseph Fiennes) and his wife
Serena Joy (Yvonne Strahovski). Offred is subject to strict rules and constant scrutiny; an improper word or deed on her part can lead to brutal punishment.
Offred, who is named after her male master like all Handmaids, can remember the ``time before '', when she was married and had a daughter, a job, a bank
account, and her own name and identity, but all she can safely do now is follow the rules of Gilead in hopes that she can someday live free again and be
reunited with her daughter. The Waterfords, key players in the rise of Gilead, have their own conflicts with the realities of the society they have helped
create.
</item 7>

<item 8>
Alcohol laws of Maine
Alcohol may be sold between the hours of 5am and 1am each day of the week. On New Year's Day, alcohol may be sold until 2 a.m.
</item 8>

<item 9>
The Handmaid's Tale
The Handmaid's Tale is a 1985 dystopian novel by Canadian author Margaret Atwood. Set in a near - future New England, in a totalitarian, Christian theonomy that
has overthrown the United States government, the novel explores themes of women in subjugation and the various means by which they gain individualism and
independence. The novel's title echoes the component parts of Geoffrey Chaucer's The Canterbury Tales, which is a series of connected stories (``The Merchant's
Tale '',`` The Parson's Tale'', etc.).
</item 9>

<item 10>
Maine
Density 43.0 / sq mi (16.6 / km) Ranked 38th Median household income $50,756 (40th) Elevation Highest point Mount Katahdin 5,270 ft (1606.4 m) Mean 600 ft (180
m) Lowest point Atlantic Ocean Sea level Before statehood District of Maine (Massachusetts) Admission to Union March 15, 1820 (23rd) Governor Paul LePage (R)
President of the Senate Michael Thibodeau (R) Legislature Maine Legislature Upper house Senate Lower house House of Representatives U.S. Senators Susan Collins
(R) Angus King (I) U.S. House delegation Chellie Pingree (D) Bruce Poliquin (R) (list) Time zone Eastern: UTC − 5 / − 4 ISO 3166 US - ME Abbreviations ME, Me.
Website www.maine.gov
</item 10>
=== END ITEM id=a6eeab0a09575390 ===
