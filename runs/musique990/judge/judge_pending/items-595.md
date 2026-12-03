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

=== ITEM id=0b04cef64627c5af ===
Gold sentences and facts:
Sentence 0: The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei, which is the Bruneian version of the NBC reality television series The Biggest Loser. This season called Lose It All because this is the biggest show of this Brunei's series and to prove to people for keep losing weight weather on the ranch or outside the ranch. This season premiered March 13, 2012. This season introduce the new trainer, Cristine Phoebe for replacing Juliana Mikael which not return for her third season.
  Fact 0.0: The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei.
  Fact 0.1: The Biggest Loser Brunei is the Bruneian version of the NBC reality television series The Biggest Loser.
  Fact 0.2: The season was called Lose It All because it is the biggest show of this Brunei series.
  Fact 0.3: The season was called Lose It All to prove to people that they should keep losing weight whether on the ranch or outside the ranch.
  Fact 0.4: The season premiered on March 13, 2012.
  Fact 0.5: The season introduced the new trainer Cristine Phoebe.
  Fact 0.6: Cristine Phoebe replaced Juliana Mikael, who did not return for her third season.
Sentence 1: The Embassy of the Philippines in Bandar Seri Begawan is the diplomatic mission of the Republic of the Philippines to the Sultanate of Brunei. Opened in 1984 after Brunei gained independence from the United Kingdom, it is currently located in the Diplomatic Enclave of Bandar Seri Begawan, behind the offices of the country's Ministry of Culture, Youth and Sports.
  Fact 1.0: The Embassy of the Philippines in Bandar Seri Begawan is the diplomatic mission of the Republic of the Philippines to the Sultanate of Brunei.
  Fact 1.1: The Embassy of the Philippines was opened in 1984, after Brunei gained independence from the United Kingdom.
  Fact 1.2: The Embassy of the Philippines is located in the Diplomatic Enclave of Bandar Seri Begawan.
  Fact 1.3: The Embassy of the Philippines is located behind the offices of the country's Ministry of Culture, Youth and Sports.
Sentence 2: Sarangani Bay is a bay located on the southern tip of Mindanao in the Philippines. It opens up to the Celebes Sea on the Pacific Ocean. General Santos City, one of the Philippines most important cities and ports, is located at the head of the bay, making the bay one of the busiest and often the sight of shipping accidents. The province of Sarangani, created in 1992, is named after the bay.
  Fact 2.0: Sarangani Bay is a bay located on the southern tip of Mindanao in the Philippines.
  Fact 2.1: Sarangani Bay opens up to the Celebes Sea on the Pacific Ocean.
  Fact 2.2: General Santos City, one of the Philippines' most important cities and ports, is located at the head of Sarangani Bay.
  Fact 2.3: Sarangani Bay is one of the busiest bays and is often the sight of shipping accidents, due to General Santos City.
  Fact 2.4: The province of Sarangani was created in 1992.
  Fact 2.5: The province of Sarangani is named after Sarangani Bay.
Sentence 3: General Santos, located on the shores of Sarangani Bay, is the most populous city in the region, but is governed independently from the province. The province of Sarangani used to be part of South Cotabato until it was made an independent province in 1992.
  Fact 3.0: General Santos is located on the shores of Sarangani Bay.
  Fact 3.1: General Santos is the most populous city in the region.
  Fact 3.2: General Santos is governed independently from the province of Sarangani.
  Fact 3.3: The province of Sarangani used to be part of South Cotabato.
  Fact 3.4: The province of Sarangani was made an independent province in 1992.

Retrieved items:
<item 1>
Lost (TV series)
For example, scenes set in a Sydney Airport were filmed at the Hawaii Convention Center, while a World War II-era bunker was used as both an Iraqi Republican
Guard installation and a Dharma Initiative research station. Scenes set in Germany during the winter were filmed at the Bernice P. Bishop Museum, with crushed
ice scattered everywhere to create snow and Russian storeshop and automobile signs on the street. Several scenes in the Season 3 finale, "Through the Looking
Glass", were shot in Los Angeles, including a hospital set borrowed from Grey's Anatomy. Two scenes during season four were filmed in London because Alan Dale,
who portrays Widmore, was at the time performing in the musical Spamalot and was unable to travel to Hawaii. Extensive archives of filming locations are tracked
at a repository at the Lost Virtual Tour.
</item 1>

<item 2>
Bogotá
Bogotá (/ ˈboʊɡətɑː /, / ˌbɒɡəˈtɑː /, / ˌboʊ - /; Spanish pronunciation: (boɣoˈta) (listen)), officially Bogotá, Distrito Capital, abbreviated Bogotá, D.C., and
formerly known as Santafé de Bogotá between 1991 and 2000, is the capital and largest city of Colombia, administered as the Capital District, although often
thought of as part of Cundinamarca. Bogotá is a territorial entity of the first order, with the same administrative status as the departments of Colombia. It is
the political, economic, administrative, industrial, artistic, cultural, and sports center of the country.
</item 2>

<item 3>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 3>

<item 4>
Dancing with the Stars (American season 24)
Episode Air date Rating / Share (18 -- 49) Viewers (millions) 18 -- 49 rank (Weekly) DVR 18 -- 49 DVR Viewers (millions) Total 18 -- 49 Total Viewers ``Week 1:
Premiere ''March 20, 2017 2.1 7 12.09 6 (tied) N / A 2.18 N / A 14.27`` Week 2'' March 27, 2017 1.7 6 11.12 11 (tied) N / A N / A N / A N / A ``Week 3: Vegas
Night ''April 3, 2017 1.5 5 10.47 13 (tied) N / A N / A N / A N / A`` Week 4: Most Memorable Year Night'' April 10, 2017 1.6 6 10.31 6 (tied) N / A 1.85 N / A
12.16 5 ``Week 5: Disney Night ''April 17, 2017 1.
</item 4>

<item 5>
Better Living TV Theater
Better Living TV Theater was an early American television program originally broadcast on ABC and later on the now defunct DuMont Television Network. The
documentary series, featuring moderator Fischer Black, ran from 1953 to 1954. The ABC version was a summer replacement series which aired on Sunday afternoons.
The final ABC broadcast occurred on August 16, 1953.
</item 5>

<item 6>
Republic of the Congo
The Republic of the Congo (French: République du Congo), also known as the Congo - Brazzaville, the Congo Republic, West Congo, the former French Congo, or
simply the Congo, is a country in Central Africa. It is bordered by five countries: Gabon and the Atlantic Ocean to the west; Cameroon to the northwest; the
Central African Republic to the northeast; the Democratic Republic of the Congo to the east and south; and the Angolan exclave of Cabinda to the southwest.
</item 6>

<item 7>
CMT Cross Country
CMT Cross Country is a television show broadcast on Country Music Television and Palladia that pairs two country music artists together. Each episode of CMT
Cross Country features a different set of stars playing together. It is similar in format to "CMT Crossroads", except that in this series, both of the two
artists are predominantly known for their country music contributions, as opposed to "Crossroads", where one of the two artists is from outside the traditional
country genre.
</item 7>

<item 8>
East Timor
Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto:
Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:``
Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34
° S 125.34 ° E ﻿ / - 8.34; 125.
</item 8>

<item 9>
Safari School
Safari School is a BBC Two reality television series presented by Dr Charlotte Uhlenbroek in which eight celebrities take part in a four-week ranger training
course in the Shamwari Game Reserve in South Africa.
</item 9>

<item 10>
The Biggest Loser Brunei: Lose It All
The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei, which is the Bruneian version of the NBC reality television
series The Biggest Loser. This season called Lose It All because this is the biggest show of this Brunei's series and to prove to people for keep losing weight
weather on the ranch or outside the ranch. This season premiered March 13, 2012. This season introduce the new trainer, Cristine Phoebe for replacing Juliana
Mikael which not return for her third season.
</item 10>

<item 11>
24: Legacy
Consisting of 12 episodes, the show follows the life of war hero Eric Carter (Corey Hawkins) using real time method of narration. Miranda Otto plays Rebecca
Ingram, the former head of the now revived Counter Terrorist Unit in Washington, D.C. Set three years after the events of 24: Live Another Day, it adheres to
the real time concept of covering the events of a 24 - hour period and begins and ends at 12: 00 p.m. However, like Live Another Day, there is a 12 - hour time
jump within the final episode.
</item 11>

<item 12>
Who Wants to Be a Millionaire?
Who Wants to Be a Millionaire? (informally Millionaire) is an international television game show franchise of British origin, created by David Briggs, Mike
Whitehill and Steven Knight. In its format, currently owned and licensed by Sony Pictures Television, large cash prizes are offered for correctly answering a
series of multiple - choice questions of increasing (or, in some cases, random) difficulty. The maximum cash prize (in the original British version) was one
million pounds. Most international versions offer a top prize of one million units of the local currency.
</item 12>

<item 13>
Republic of the Congo
The capital, Brazzaville, is located on the Congo River, in the south of the country, immediately across from Kinshasa, the capital of the Democratic Republic
of the Congo.
</item 13>

<item 14>
Communications in Somalia
The Mogadishu-based Somali National Television is the principal national public service broadcaster. On March 18, 2011, the Ministry of Information of the
Transitional Federal Government began experimental broadcasts of the new TV channel. After a 20-year hiatus, the station was shortly thereafter officially
re-launched on April 4, 2011. SNTV broadcasts 24 hours a day, and can be viewed both within Somalia and abroad via terrestrial and satellite platforms.
</item 14>

<item 15>
KAGH-FM
KAGH-FM (104.9 FM, "Today's Country 104.9") is a radio station licensed to serve Crossett, Arkansas, United States. The station is owned by Crossett Radio and
licensed to Peggy S. Medlin's Ashley County Broadcasters, Inc.
</item 15>

<item 16>
CBC Television
Some stations that broadcast from smaller cities are private affiliates of the CBC, that is, stations which are owned by commercial broadcasters but
predominantly incorporate CBC programming within their schedules. Such stations generally follow the CBC schedule, airing a minimum 40 hours per week of network
programming. However, they may opt out of some CBC programming in order to air locally produced programs, syndicated series or programs purchased from other
broadcasters, such as CTV Two, which do not have a broadcast outlet in the same market. In these cases, the CBC programming being displaced may be broadcast at
a different time than the network, or may not be broadcast on the station at all. Most private affiliates generally opt out of CBC's afternoon schedule and
Thursday night arts programming. Private affiliates carry the 10 p.m. broadcast of The National as a core part of the CBC schedule, but generally omitted the 11
p.m. repeat (which is no longer broadcast). Most private affiliates produce their own local newscasts for a duration of at least 35 minutes. Some of the private
affiliates have begun adding CBC's overnight programming to their schedules since the network began broadcasting 24 hours a day.
</item 16>

<item 17>
Tucson, Arizona
The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of
the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are:
KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University
of Arizona (as is sister station KUAS 27).
</item 17>

<item 18>
Free Sh!t Men
Free Sh!t Men is a TV reality show devised by Stephen Wools and Josh Lefers that originated in the Melbourne, Australia. The show is produced by Channel V
Australia, Big Dog Productions and WTFN. The show is known for its stunts, reality and comedic premises.
</item 18>

<item 19>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 19>

<item 20>
KYSE
KYSE is a Regional Mexican radio station at 94.7 FM in El Paso, Texas, airing the "La Tricolor " format from its owner, Entravision Communications. The station
has been an Alternative Rock station KHRO (Hero 94.7) and Country stations KATM and KSET. Its studio facilities are located on North Mesa Street/Highway 20 in
northwest El Paso, and its transmitter is located atop the Franklin Mountains in the El Paso city limits.
</item 20>

<item 21>
CNBC Tonight
CNBC Tonight is a weeknight business news programme broadcast live from 1800 - 2000 HK/SG/TWN time on CNBC Asia from 16 February 2005 to 16 December 2005. It
took the timeslot vacated by 3 former CNBC Asia programmes, "Business Center", "The Asian Wall Street Journal" and "e". The two-hour programme combined the mix
of Asian and global news headlines, corporate news and personal finance. It also featured upscale lifestyle features on travel, health, food and leisure. CNBC
Tonight was co-hosted by May Lee and Teymoor Nabili.
</item 21>

<item 22>
South Cotabato
General Santos, located on the shores of Sarangani Bay, is the most populous city in the region, but is governed independently from the province. The province
of Sarangani used to be part of South Cotabato until it was made an independent province in 1992.
</item 22>

<item 23>
Kanta Pilipinas
Kanta Pilipinas (English: "Sing Philippines") is a reality singing competition that airs on TV5. It is hosted by Rico Blanco, Rivermaya's former lead vocalist.
With the tagline "Kanta Mo, Kwento Mo, Kapatid" (Your Song, Your Story, Sibling), the show premiered on February 9, 2013. The show airs every Saturday at 9:00
PM (PST).
</item 23>

<item 24>
Santa Monica, California
Santa Monica has a bike action plan and recently launched a Bicycle sharing system in November 2015. The city is traversed by the Marvin Braude Bike Trail.
Santa Monica has received the Bicycle Friendly Community Award (Bronze in 2009, Silver in 2013) by the League of American Bicyclists. Local bicycle advocacy
organizations include Santa Monica Spoke, a local chapter of the Los Angeles County Bicycle Coalition. Santa Monica is thought to be one of the leaders for
bicycle infrastructure and programming in Los Angeles County.[citation needed]
</item 24>

<item 25>
Olympic Channel (American TV channel)
Olympic Channel Launched July 15, 2017 (2017 - 07 - 15) (as the Olympic Channel) Owned by NBC Olympics United States Olympic Committee NBC Sports Group
(NBCUniversal) Picture format 1080i HDTV Slogan Home of Team USA Country United States Language English Broadcast area Nationwide Headquarters New York City,
New York Colorado Springs, Colorado Formerly called Bravo HD+ (2003 -- 2004) Universal HD (2004 -- 2017) Sister channel (s) NBCSN Golf Channel NBC Sports
Regional Networks Website Official website Availability Satellite DirecTV Channel 624 Dish Network Channel 389 Cable Xfinity Channel 1419 Altice USA Channel 225
Available on some cable systems Channel slots vary on each provider IPTV AT&T U-verse Channel 667 (SD) Channel 1667 (HD) Verizon FIOS Channel 91 (SD) Channel
591 (HD) Streaming media Hulu PlayStation Vue Sling TV DirecTV Now YouTube TV Fubo TV Internet Protocol television
</item 25>

<item 26>
News World India
News World India Launched August 2015 Owned by F7 Broadcast Pvt. Ltd. Picture format 4: 3 (576i, SDTV) Country India Language Hindi Broadcast area PAN India
Headquarters Film City, Noida, Uttar Pradesh Website (1) (2) (3) Availability Satellite Tata Sky Channel No. 525 Airtel Channel No. 324 Den Channel No. 312 (UP,
UK) Cable DigiCable Channel No. 225 (Mumbai, Maharashtra) InDigital Channel No 380 (Mum, MH) Den Channel No 326 (Mum, MH) JPR Digital Channel No. 185 (Mum, MH)
DIGI Space Channel No. 176 (Mum, MH) SSS Channel No. 172 (Mum, MH) Hathway Channel No. 226 (Mum, MH) Digicable Channel No. 205 (MP Bhopal) Digicable Channel No.
307 (Indore) Digicable Channel No. 225 (Jabalpur)
</item 26>

<item 27>
Lost (TV series)
Lost was filmed on Panavision 35 mm cameras almost entirely on the Hawaiian island of Oahu given the easily accessible, wide diversity of filming locations. The
original island scenes for the pilot were filmed at Mokulē'ia Beach, near the northwest tip of the island. Later beach scenes take place in secluded spots of
the famous North Shore. Cave scenes in the first season were filmed on a sound stage built at a Xerox parts warehouse, which had been empty since an employee
mass shooting took place there in 1999.  In 2006, the sound-stage and production offices moved to the Hawaii Film Office-operated Hawaii Film Studio, where the
sets depicting Season 2's "Swan Station" and Season 3's "Hydra Station" interiors were built.Various urban areas in and around Honolulu are used as stand-ins
for locations around the world, including California, New York, Iowa, Miami, South Korea, Iraq, Nigeria, United Kingdom, Paris, Thailand, Berlin, Maldives, and
Australia.
</item 27>

<item 28>
Family Rosary Crusade (TV program)
The Family Rosary Crusade is a multi-media based ministry in the Philippines. In the 1950s, Reverend Father Fr. Patrick Peyton, CSC came to the Philippines upon
the invitation of the Dominican Fathers, or Order of Preachers, to conduct and speak on his worldwide efforts to promote the praying of the Family Rosary all
over the world. Father Peyton was warmly welcomed in the Philippines and from thereon, his mission has grown and expanded all over the country. Father Peyton
died in 1992, but his mission in the Philippines continues to date with programs airing in various radio and television networks.
</item 28>

<item 29>
The Real World: Cancun
The Real World: Cancun is the twenty-second season of MTV's reality television series "The Real World", which focuses on a group of diverse strangers living
together for several months in a different city each season, as cameras follow their lives and interpersonal relationships. It is the only season of "The Real
World" to be filmed in Mexico.
</item 29>

<item 30>
The Biggest Loser (season 1)
The Biggest Loser (season 1) is the first season of the NBC reality television series entitled "The Biggest Loser", which premiered on October 19, 2004. The
show features overweight contestants competing to lose the largest percentage of their body weight and receive the title of 'Biggest Loser,' along with a
$250,000 grand prize. The first season featured twelve contestants divided into two teams of six players. The teams were each led by a personal trainer, Bob
Harper with the Blue Team and Jillian Michaels with the Red Team. The first season was hosted by Caroline Rhea.
</item 30>

<item 31>
Celebrity Big Brother (American TV series)
The main television coverage of Celebrity Big Brother was screened on CBS during the winter of the 2017 -- 18 network television season. CBS decided to schedule
the spin - off during the February 2018 sweeps period to counterprogram NBC's coverage of the 2018 Winter Olympics. Episodes aired on Sundays, Mondays,
Wednesdays, and Fridays with two special episodes on Thursday, February 8 and Saturday, February 24. All episodes aired for one hour and aired from 8: 00 - 9:
00 p.m. EST; the Friday episodes and the season finale, however, ran for two hours each (from 8: 00 - 10: 00 p.m. EST). The live Internet feeds returned for the
American version of Celebrity Big Brother as part of CBS All Access. Alongside the weekly shows on CBS, the companion series Big Brother: After Dark returned on
Pop under the title Celebrity Big Brother: After Dark. The show provided live coverage nightly from inside the House.
</item 31>

<item 32>
Winners & Losers
Winners & Losers is an Australian television drama series first broadcast on the Seven Network on 22 March 2011. It was created by the producers of "Packed to
the Rafters" and is aired in the show's former time slot. "Winners & Losers" focuses on the lives of four women living in Melbourne, after they win a large
amount of money in the Oz Lotto. Seven renewed "Winners & Losers" for a second season in July 2011 and it began airing from 26 June 2012. Two months later, it
was announced the series had been renewed for a third season. A fourth season was confirmed on 19 December 2013. A fifth season was confirmed on 3 December
2014.
</item 32>

<item 33>
Karolyi Ranch
The USA Gymnastics National Team Training Center at Karolyi Ranch or simply Karolyi Ranch in unincorporated Walker County, Texas, southeast of Huntsville, was a
gymnastics camp facility which was the site of the main training center for the United States women's national gymnastics team, located 70 miles (110 km) north
of Houston within the Sam Houston National Forest. From 2001 to 2018, it was the USA Gymnastics' national training facility for women's artistic, trampoline,
and rhythmic gymnastics disciplines.
</item 33>

<item 34>
Whose Line Is It Anyway? (American TV series)
Whose Line Is It Anyway? Genre Comedy Created by Dan Patterson Mark Leveson Presented by Drew Carey Aisha Tyler Starring Ryan Stiles Colin Mochrie Wayne Brady
Country of origin United States Original language (s) English No. of seasons 14 No. of episodes 314 (list of episodes) Production Running time 22 minutes
Production company (s) Hat Trick Productions Warner Bros. Television Angst Productions Warner Horizon Television Release Original network ABC (1998 -- 2004) ABC
Family (2005 -- 2007) The CW (2013 --) Picture format 4: 3 (ABC) HDTV 1080i (The CW) Original release August 5, 1998 (1998 - 08 - 05) -- present Chronology
Related shows Whose Line Is It Anyway? (UK TV series) External links Website
</item 34>

<item 35>
Olympic Games ceremony
Each country's delegation is led by a sign with the name of their country and by their nation's flag. Traditionally, Greece always enters first and leads the
parade because of its historical status as the progenitor of the Olympics, and the host nation enters last. All other participating teams enter after Greece and
before the host nation, in order according to a language selected by the organizing committee for those games, which is usually the dominant language in the
area of the host city. Announcers announce each country's name in English, French and the dominant language of the area of the host city, if neither English nor
French is the dominant language.
</item 35>

<item 36>
New York City
The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all
headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network,
AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering
music and culture in city neighborhoods and city government.
</item 36>

<item 37>
My Dad Is Better than Your Dad
My Dad Is Better than Your Dad was a reality sports TV show on NBC that premiered on February 18, 2008. The show was produced by Mark Burnett, producer of other
shows like "Survivor", "The Apprentice", and "Are You Smarter Than a 5th Grader?", and was hosted by actor Dan Cortese. Four teams of children and their fathers
competed in each episode, with the winning team having the chance to win up to $50,000.
</item 37>

<item 38>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 38>

<item 39>
DXAQ-AM
DXAQ (1404 kHz Davao City) Kingdom Radio was a flagship AM station of ACQ-Kingdom Broadcasting Network in the Philippines. The station's studio is located along
Philippine-Japan Friendship Highway, Catitipan in Davao City.
</item 39>

<item 40>
Anthony Bourdain: Parts Unknown
Anthony Bourdain: Parts Unknown is an American travel and food show on CNN which premiered on April 14, 2013. In the show, Anthony Bourdain travels the world
uncovering lesser-known places and exploring their cultures and cuisine. The show won ten Primetime Emmy Awards out of 31 nominations, as well as a 2013 Peabody
Award. The digital series Explore Parts Unknown, an editorial partnership with Roads & Kingdoms, won a Primetime Emmy Award for Outstanding Short Form
Nonfiction or Reality Series. Parts Unknown aired the last collection of episodes on CNN in the autumn of 2018. The series finale, titled "Lower East Side" —
bringing Bourdain's culinary travelogue full circle back to Bourdain's hometown of New York — aired November 11, 2018.
</item 40>

<item 41>
Ex on the Beach (American TV series)
Ex on the Beach Genre Reality game show Presented by Romeo Miller Country of origin United States Original language (s) English No. of seasons No. of episodes
10 Production Location (s) Hilo, Hawaii Release Original network MTV Original release April 19, 2018 (2018 - 04 - 19) -- present Chronology Related shows Are
You the One? The Bachelor The Bachelorette Bad Girls Club Big Brother The Challenge Vanderpump Rules External links Website
</item 41>

<item 42>
Fox Sports West and Prime Ticket
Fox Sports West and Prime Ticket are American regional sports networks owned by The Walt Disney Company, and operate as Fox Sports Networks affiliates. The
channels broadcast regional coverage of professional and collegiate sports events in California, focusing primarily on professional sports teams based in the
Greater Los Angeles area. Fox Sports West and Prime Ticket maintain general offices and studios based at the Staples Center in Downtown Los Angeles.
</item 42>

<item 43>
Premier League
The Premier League is particularly popular in Asia, where it is the most widely distributed sports programme. In Australia, Fox Sports broadcasts almost all of
the season's 380 matches live, and Foxtel gives subscribers the option of selecting which Saturday 3pm match to watch. In India, the matches are broadcast live
on STAR Sports. In China, the broadcast rights were awarded to Super Sports in a six-year agreement that began in the 2013–14 season. As of the 2013–14 season,
Canadian broadcast rights to the Premier League are jointly owned by Sportsnet and TSN, with both rival networks holding rights to 190 matches per season.
</item 43>

<item 44>
Legal Help Desk
Legal Help Desk (abbreviated as Legal HD) is a legal-consulting public affairs show that aired on CNN Philippines since November 26, 2012. It is hosted by Atty.
Karen Jimeno.
</item 44>

<item 45>
Big Brother (American TV series)
The series currently has two spin - offs: Big Brother: Over The Top, which was the first reality game show to air exclusively on a streaming platform airing in
Fall 2016 on CBS's streaming service, CBS All Access; and Celebrity Big Brother, set to air on CBS in early 2018.
</item 45>

<item 46>
Chris Harrison
Christopher Bryan Harrison (born July 26, 1971) is an American television and game show host, best known for his role as host of the ABC reality television
dating show, The Bachelor since 2002, and its spin - offs The Bachelorette since 2003, Bachelor Pad from 2010 to 2012, Bachelor in Paradise since 2014, the
first season of Bachelor in Paradise: After Paradise in 2015, Bachelor Live in 2016, and The Bachelor Winter Games in 2018. He has also served as the host of
the syndicated version of Who Wants to Be a Millionaire? since 2015.
</item 46>

<item 47>
Thrill of a Lifetime
Thrill of a Lifetime is a television reality series (before that term was coined) created by Sidney M. Cohen (who also directed many of the episodes) and Willie
Stein. It was telecast from 1981 to 1988 in Canada on the CTV network. "Thrill of a Lifetime" gave viewers the chance to live their dreams, with thrills ranging
from daredevil adventures to the romantic. The program was hosted by Doug Paulson, with Teri Austin joining as co-host later in its run. One of the program's
more notable episodes was in its first season, when it arranged for an aspiring model named Shannon Tweed to pose for Playboy, which led to her becoming 1982's
Playmate of the Year and launching an acting career.
</item 47>

<item 48>
Bigg Boss
Bigg Boss is a Hindi (Bollywood) adaption of Big Brother created in Netherlands by John de Mol Jr., largely based on the Celebrity Big Brother model owned by
the Endemol Shine Group. The show was named Bigg Boss and a house was constructed for the purpose of the show at Lonavla in Maharashtra. Bigg Boss debuted on
television in 2006 through Sony Entertainment Television with Arshad Warsi as the host. The show gained popularity after Shilpa Shetty emerged as the winner in
Celebrity Big Brother 5 (UK) and replaced Warsi as the host in the second season of Bigg Boss. From the second season, the show has moved to Viacom 18's Colors.
</item 48>

<item 49>
Borat's Television Programme
Borat's Television Programme is a two-part compilation spin-off of "Da Ali G Show" by British television station Channel 4. The show features Borat Sagdiyev (,
) in the United States learning about the local culture and customs, much in the vein of the later movie "Borat: Cultural Learnings of America for Make Benefit
Glorious Nation of Kazakhstan". The two episodes contain Borat and Brüno segments from "Ali G in da USA", along with new and unseen interviews and shenanigans.
</item 49>

<item 50>
The Big Story (radio and TV series)
The Big Story is an American radio and television crime drama which dramatized the true stories of real-life newspaper reporters. The only continuing character
was the narrator, Bob Sloane.
</item 50>

<item 51>
CBC Television
With the closure of E! and other changes in the media landscape, several former CBC affiliates have since joined City or Global, or closed altogether.
</item 51>

<item 52>
Who Wants to Be a Superhero?
Who Wants to Be a Superhero? was a super hero genre reality TV series broadcast on the Sci Fi Channel produced by Nash Entertainment and POW! Entertainment. The
show was created by Stan Lee and Nash Entertainment. a junior version of the show was broadcast on BBC Two/CBBC in the UK.
</item 52>

<item 53>
Cash Cab (American game show)
Cash Cab Title card for both Canadian and U.S. versions Genre Game show Created by Adam Wood Presented by Ben Bailey (New York version) Beth Melewski (Chicago
version) Country of origin United States Original language (s) English No. of seasons 6 Production Producer (s) Lion Television Running time 24 -- 26 minutes
Release Original network Discovery Channel Original release December 5, 2005 (2005 - 12 - 05) -- April 18, 2012 (2012 - 04 - 18) Chronology Related shows Cash
Cab External links Official website dsc.discovery.com/fansites/cashcab/cashcab.html
</item 53>

<item 54>
Who Wants to Be a Millionaire (American game show)
The original U.S. version aired on ABC from August 16, 1999 to June 27, 2002, and was hosted by Regis Philbin. The daily syndicated version of the show began
airing on September 16, 2002, and was hosted for eleven seasons by Meredith Vieira until May 31, 2013. Later hosts included Cedric the Entertainer in the 2013
-- 14 season, Terry Crews in the following season (2014 -- 15), and Chris Harrison, who began hosting on September 14, 2015.
</item 54>

<item 55>
Sarangani Bay
Sarangani Bay is a bay located on the southern tip of Mindanao in the Philippines. It opens up to the Celebes Sea on the Pacific Ocean. General Santos City, one
of the Philippines most important cities and ports, is located at the head of the bay, making the bay one of the busiest and often the sight of shipping
accidents. The province of Sarangani, created in 1992, is named after the bay.
</item 55>

<item 56>
The Million Dollar Drop
The Million Dollar Drop is a game show which airs on Nine Network in Australia and is based on the UK series "The Million Pound Drop Live". However, unlike the
original UK version, it is not broadcast live, and there are several changes to the format. The show premiered on 21 March 2011 and is hosted by Eddie McGuire.
</item 56>

<item 57>
Embassy of the Philippines, Bandar Seri Begawan
The Embassy of the Philippines in Bandar Seri Begawan is the diplomatic mission of the Republic of the Philippines to the Sultanate of Brunei. Opened in 1984
after Brunei gained independence from the United Kingdom, it is currently located in the Diplomatic Enclave of Bandar Seri Begawan, behind the offices of the
country's Ministry of Culture, Youth and Sports.
</item 57>

<item 58>
Maa Exchange
Maa Exchange is a Hindi language Indian reality television series which premiered on January 12, 2011 on Sony TV. The series is an Indian version of popular
international reality show, "Wife Swap" and is produced by Ronnie Screwvala of UTV Software Communications.
</item 58>

<item 59>
La Ferme Célébrités
La Ferme Célébrités is the French version of the international TV show "The Farm", produced in France by Endemol and broadcast on TF1. A certain number of
B-List celebrities (about 14) appear on it. The show was running in 2004 and 2005, then in 2010. It was hosted by Christophe Dechavanne and Patrice Carmouze in
2004 and 2005 . The farm was located in Visan, Vaucluse in the first seasons. For the season 3, the farm is located in South Africa, Benjamin Castaldi (who
hosted the French Pop Idol and the French Big Brother, "Secret Story") and Jean-Pierre Foucault (Miss France and Who wants to be a millionaire?) are the new
hosts.
</item 59>

<item 60>
Ex on the Beach (British TV series)
The seventh series of the show began on 20 June 2017. This series was filmed on location on the island of Bali in Indonesia. The series was confirmed on 26
February 2017. The cast members for the series were confirmed on 23 May 2017 which include Geordie Shore stars Chloe Ferry and Marty McKenna, Love Island
contestants Max Morley and Josh Ritchie, as well as Beauty School Cop Outs cast member Savannah Kemplay. Marty and Josh had previously appeared in the third and
sixth series of the show respectively.
</item 60>

<item 61>
The Biggest Loser (season 5)
The Biggest Loser: Couples is the fifth season of the NBC reality television series "The Biggest Loser". The fifth season premiered on January 1, 2008 with ten
overweight couples competing for a cash prize of $250,000. This season featured Alison Sweeney as the host, with trainers Bob Harper and Jillian Michaels; all
three returning from season four.
</item 61>

<item 62>
CBC Television
On August 18, 2011, the CRTC issued a decision that allows CBC's mandatory market rebroadcasting transmitters in analogue to remain on-air until August 31,
2012. Before that deadline, CBC's licence renewal process would take place and CBC's digital transition plans would be examined as part of that process. The
requirement remains for all of CBC's full-power transmitters occupying channels 52 to 69 to either relocate to channels 2 to 51 or become low-power
transmitters. In some cases, CBC has opted to reduce the power of existing transmitters to low-power transmitters, which will result in signal loss for some
viewers.
</item 62>

<item 63>
The Biggest Loser (season 16)
The Biggest Loser: Glory Days is the sixteenth season of The Biggest Loser which premiered on September 11, 2014 on NBC. Bob Harper and Dolvett Quince returned
as trainers, while Jillian Michaels decided to leave the show. There are two new trainers this season: Jessie Pavelka and Jennifer Widerstrom. This season, the
contestants are all former athletes including former National Football League players and Olympic Gold medalists. The contestants competed to win a $250,000
prize which was awarded to Toma Dobrosavljevic, the contestant with the highest percentage of weight loss.
</item 63>

<item 64>
RCBC Plaza
The RCBC Plaza was designed by international architectural firm Skidmore, Owings & Merrill, LLP, in cooperation with local architectural firm W.V. Coscolluela &
Associates. The structural design was provided by international engineering company Skilling Ward Magnusson Barkshire in cooperation with local engineering
company R.S. Caparros Associates & Company. Project management services was provided by Bovis Lend Lease, while construction management works were provided by
Pacific Orient Consultants & Management, Inc. The Main Contractor was ECW Joint Venture consisting of EEI Corporation (Philippines), Concrete Constructions
(Australia) and Walter Bau (Germany). The superstructure construction works were self performed by ECW JV. EEI Corporation is also a part of the Yuchengco Group
of Companies.
</item 64>

<item 65>
KABG
KABG (98.5 MHz) is an American radio station licensed to Los Alamos, New Mexico serving the Santa Fe and Albuquerque radio markets. It is owned by American
General Media and has a classic hits format playing top 40 hits mostly from the 1970s to the early 1990s. Its studios are located in Northeast Albuquerque and
the transmitter tower is located west of Los Alamos, New Mexico.
</item 65>

<item 66>
Proof of Life
The Republic of Tecala, where most of Proof of Life is set, is a fictional South American country. Tecala has long been the scene of an internal conflict
between its government forces and the Liberation Army of Tecala (ELT). The ELT was originally a Marxist guerrilla group supported by the Soviet Union, but after
the Soviet Union's dissolution in 1991, the ELT's primary source of funding fell through, and they began kidnapping people for ransom to fund their operations.
A map seen in the film is that of Ecuador. The country's capital Quito was chosen along with the eastern jungle and the nearby city of Baños de Agua Santa in
the Ecuadorian Andes.
</item 66>

<item 67>
Territory Cops
Territory Cops is an Australian factual television show that looks at the work of the police in Northern Territory, Australia. This observational documentary
series began on the Crime and Investigation Network, premiering on 11 October 2012.
</item 67>

<item 68>
Mexico City
Association football is the country's most popular and most televised franchised sport. Its important venues in Mexico City include the Azteca Stadium, home to
the Mexico national football team and giants América, which can seat 91,653 fans, making it the biggest stadium in Latin America. The Olympic Stadium in Ciudad
Universitaria is home to the football club giants Universidad Nacional, with a seating capacity of over 52,000. The Estadio Azul, which seats 33,042 fans, is
near the World Trade Center Mexico City in the Nochebuena neighborhood, and is home to the giants Cruz Azul. The three teams are based in Mexico City and play
in the First Division; they are also part, with Guadalajara-based giants Club Deportivo Guadalajara, of Mexico's traditional "Big Four" (though recent years
have tended to erode the teams' leading status at least in standings). The country hosted the FIFA World Cup in 1970 and 1986, and Azteca Stadium is the first
stadium in World Cup history to host the final twice.
</item 68>

<item 69>
Bodyguard (British TV series)
Bodyguard Genre Drama Political thriller Created by Jed Mercurio Written by Jed Mercurio Directed by Thomas Vincent John Strickland Starring Richard Madden
Keeley Hawes Composer (s) Ruth Barrett Ruskin Williamson Country of origin United Kingdom Original language (s) English No. of series No. of episodes 6 (list of
episodes) Production Executive producer (s) Simon Heath Jed Mercurio Elizabeth Kilgarriff Producer (s) Priscilla Parish Eric Coulter Production location (s)
London, UK Cinematography John Lee Editor (s) Steve Singleton (ep 1 -- 3) Andrew John McClelland (ep 4 -- 6) Running time 56 -- 75 minutes Production company
(s) World Productions Distributor ITV Studios Global Entertainment Release Original network BBC One Picture format 1080i Audio format Stereo Original release 26
August 2018 (2018 - 08 - 26) -- present External links BBC Website Production website
</item 69>

<item 70>
The Big Arvo
The Big Arvo, originally titled The Big Breakfast, is an Australian television program that was broadcast on the Seven Network from 1999 until 2005. It began in
a morning timeslot under the name of "The Big Breakfast", before moving to the afternoon to make way for "AMV: All Music Video" and "Sunrise". The program was
presented by four hosts, who hosted the show in a large model bus. The program included segments such as "cool job" and "dare" to amuse younger viewers and to
teach viewers who had outgrown "Play School". It appeared in "K-Zone" magazine to celebrate 500 episodes.
</item 70>

<item 71>
Melbourne
Television shows are produced in Melbourne, most notably Neighbours, Kath & Kim, Winners and Losers, Offspring, Underbelly , House Husbands, Wentworth and Miss
Fisher's Murder Mysteries, along with national news-based programs such as The Project, Insiders and ABC News Breakfast. Melbourne is also known as the game
show capital of Australia; productions such as Million Dollar Minute, Millionaire Hot Seat and Family Feud are all based in Melbourne. Reality television
productions such as Dancing with the Stars, MasterChef, The Block and The Real Housewives of Melbourne are all filmed in and around Melbourne.
</item 71>

<item 72>
CBC Television
Private CBC affiliates are not as common as they were in the past, as many such stations have been purchased either by the CBC itself or by Canwest Global or
CHUM Limited, respectively becoming E! or A-Channel (later A, now CTV Two) stations. One private CBC affiliate, CHBC-TV in Kelowna, joined E! (then known as CH)
on February 27, 2006. When a private CBC affiliate reaffiliates with another network, the CBC has normally added a retransmitter of its nearest O&O station to
ensure that CBC service is continued. However, due to an agreement between CHBC and CFJC-TV in Kamloops, CFJC also disaffiliated from the CBC on February 27,
2006, but no retransmitters were installed in the licence area. Former private CBC affiliates CKPG-TV Prince George and CHAT-TV Medicine Hat disaffiliated on
August 31, 2008 and joined E!, but the CBC announced it will not add new retransmitters to these areas. Incidentally, CFJC, CKPG and CHAT are all owned by an
independent media company, Jim Pattison Group.
</item 72>

<item 73>
2015 Copa América
Originally, it was to be hosted by Brazil, as suggested by the Brazilian Football Confederation (CBF) in February 2011 due to CONMEBOL's rotation policy of
tournaments being held in alphabetical order. However, due to the organization of the 2013 FIFA Confederations Cup, 2014 FIFA World Cup and the 2016 Summer
Olympics in that country, Brazil decided against also hosting the Copa América. CONMEBOL’s president Nicolas Leoz had mentioned the possibility of the
tournament being organized in Mexico (despite this country not being a member of CONMEBOL) as part of the federation's centenary celebrations. Brazil and
Chile's Football Federations discussed the idea of swapping around the order of being hosts of the 2015 and 2019 tournaments. The swap was made official in May
2012.
</item 73>

<item 74>
The Weight of the Nation
The Weight of the Nation is a four-part documentary series produced by American cable television network HBO. Addressing the growing obesity epidemic in the
United States, it was first aired in May 2012.
</item 74>

<item 75>
ISO 3166-2:GA
ISO 3166-2:GA is the entry for Gabon in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 75>

<item 76>
General Hospital
General Hospital (commonly abbreviated GH) is an American daytime television medical drama. It is listed in Guinness World Records as the longest - running
American soap opera in production and the second longest - running drama in television in American history after Guiding Light. Concurrently, it is the world's
third longest - running scripted drama series in production after British serials The Archers and Coronation Street, as well as the world's second - longest -
running televised soap opera still in production. General Hospital premiered on the ABC television network on April 1, 1963. Same - day broadcasts as well as
classic episodes were aired on SOAPnet from January 20, 2000, to December 31, 2013, following Disney - ABC's decision to discontinue the network. General
Hospital is the longest - running serial produced in Hollywood, and the longest - running entertainment program in ABC television history. It holds the record
for most Daytime Emmy Awards for Outstanding Drama Series, with 13 wins.
</item 76>

<item 77>
The Biggest Loser (season 2)
The Biggest Loser (season 2) is the second season of the NBC competitive reality television series entitled "The Biggest Loser". The second season premiered on
September 13, 2005, and like season one features overweight contestants who compete by trying to lose the most weight. The show is hosted by comedian Caroline
Rhea, with Bob Harper and Jillian Michaels joining as the
</item 77>

<item 78>
New York Giants Radio Network
The New York Giants Radio Network is a broadcast radio network based in New York City, the official radio broadcaster of the New York Giants. The network's
radio broadcasts are currently flagshipped at WFAN, a station owned by CBS Radio. Overflow radio casts air on WCBS, WFAN's corporate sibling
</item 78>

<item 79>
Calle 7 (season 2)
The second season of Calle 7 began on Monday, August 3 of 2009. The new competitors were presented, and called "Challenging Team", they will team up to compete
against the well known "Team Calle 7" that includes the first season winner Francisco "Chapu" Puelles. The competition system is the same as the one utilized in
the first season; On Mondays and Wednesdays, the two teams compete in three events, each worth 100, 200 and 300 points. The winner of those days is saved from
competing in elimination, while the loser has to compete among themselves on Tuesdays and Thursdays to elect a nominated team member. The elimination
competition is on Fridays, and the loser leaves Calle 7 for ever. This season is formally presented Jean Philippe Cretton as the co-host of Calle 7.
</item 79>

<item 80>
The Pacific Century
The Pacific Century was a 1992 PBS Emmy Award winning ten-part documentary series narrated by Peter Coyote about the rise of the Pacific Rim economies. Alex
Gibney was the writer for the series, and Frank Gibney, his father, wrote the companion trade book, "The Pacific Century: America and Asia in a Changing World".
The companion college textbook, "Pacific Century: The Emergence of Modern Pacific Asia," was written and edited by E. Mark Borthwick. The series was a
co-production of the Pacific Basin Institute and KCTS-TV in Seattle. Principle funding was provided by the Annenberg Foundation.
</item 80>

<item 81>
Richard Hatch (Survivor contestant)
Richard Holman Hatch Jr (born April 8, 1961) is an American former reality television contestant. In 2000, he won the first season of the CBS reality series
Survivor. He was a contestant on a subsequent All - Stars season of Survivor, on one season of Celebrity Apprentice, and on one season of The Biggest Loser.
</item 81>

<item 82>
The Good Doctor (TV series)
The Good Doctor began airing on September 25, 2017, on ABC in the United States, and on CTV in Canada. Sky Living acquired the broadcast rights for the United
Kingdom and Ireland. Seven Network airs the series in Australia.. Wowow, the largest Japanese private satellite and pay - per - view television network in Japan
acquired the rights to broadcast the series beginning in April 2018.
</item 82>

<item 83>
Os Nossos Dias
A popular soap opera (or telenovela) in Portugal running from 2013 to present, "Os Nossos Dias" follows the daily lives of its many characters. Among the
typical soap opera-esque romances featured in the show, significant social-awareness issues have also been featured, i.e., domestic violence, living with HIV,
and homophobia. Despite the thoughtful, progressive, and socially responsible scripts and production of "Os Nossos Dias", in 2015, RTP (the national television
station airing the show), garnered widespread international criticism for censoring two scenes showing two of the major male characters, portrayed by Duarte
Gomes and Sisley Dias, kissing as part of a major 'coming out' gay storyline.
</item 83>

<item 84>
Ali Vincent
Alison "Ali" Vincent is the winner of the of the fitness reality television show "The Biggest Loser", which aired in early 2008. Vincent's in-competition weight
loss of 112 pounds earned her a $250,000 prize, and the first win by a female of a United States "The Biggest Loser" season. Vincent is to be featured as a
spokeswoman in print and television advertisements for fitness center chain 24 Hour Fitness, Biggest Loser ProteinG manufactured by Designer Whey and Infinity
Insurance.
</item 84>

<item 85>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 85>

<item 86>
Jeffrey Peterson
Philippines Society, a Washington, D.C. based private sector initiative chaired by U.S. Ambassador John Negroponte and former AIG Chairman Maurice "Hank"
Greenberg. A prominent picture of Peterson with Benigno Aquino III, former President of the Philippines, was set at the Malacañang Palace and featured in a 2017
print publication.According to Maricopa County's property records, Peterson owned a residence in the same condominium as Arizona Senator John McCain.
</item 86>

<item 87>
Arena Football League
For the 2013 season, the league's new national broadcast partner was the CBS Sports Network. CBSSN would air 19 regular season games and two playoff games. CBS
would also air the ArenaBowl, marking the first time since 2008 that the league's finale aired on network television. Regular season CBSSN broadcast games are
usually on Saturday nights. As the games are being shown live, the start times are not uniform as with most football broadcast packages, but vary with the time
zone in which the home team is located. This means that the AFL may appear either prior to or following the CBSSN's featured Major League Lacrosse game.
</item 87>

<item 88>
When Love Comes to Town (TV series)
When Love Comes to Town is an Australian dating reality television series that first aired on the Nine Network on 20 May 2014. The series is hosted by Natalie
Gruzlewski, who previously also hosted a similar series The Farmer Wants a Wife.
</item 88>

<item 89>
999 ABC Broken Hill
999 ABC Broken Hill is an ABC Local Radio station based in Broken Hill and broadcasting to the surrounding outback region in New South Wales, including the
towns of Menindee, White Cliffs and Silverton.
</item 89>

<item 90>
Wild Case Files
Wild Case Files is a documentary television series that premiered in the United Kingdom in July 2006 on the National Geographic Channel.
</item 90>

<item 91>
Republic of the Congo
The Republic of the Congo ( , ), also known as Congo-Brazzaville, the Congo Republic, West Congo, ROC or simply the Congo, is a country located in the western
coast of Central Africa. It is bordered by five countries: Gabon to its west; Cameroon to its northwest and the Central African Republic to its northeast; the
Democratic Republic of the Congo to the southeast and the Angolan exclave of Cabinda to its south; and the Atlantic Ocean to its southwest.
</item 91>

<item 92>
Big Brother Naija (season 3)
Big Brother Naija 2018, also known as Big Brother Naija: Double Wahala is the third season of the Nigerian version of the reality show Big Brother. It was
launched on 28 January 2018 on DStv channel 198. Ex-housemate Ebuka Obi - Uchendu from season one as the host.
</item 92>

<item 93>
WYFG
WYFG is a radio station simulcasting the Bible Broadcasting Network for the Gaffney, Spartanburg, and Greenville areas of South Carolina as well as some of the
western suburbs of the Charlotte area.
</item 93>

<item 94>
Commonwealth Elementary School
Commonwealth Elementary School, located in Quezon City, Philippines, is a grade school with the largest student enrolment in the city with approximately 13,000
students in 2007. The school is one of the biggest elementary schools in the country, and is one of the world's most populous grade schools.
</item 94>

<item 95>
America's Got Talent
During seasons one through six (2006 -- 11), the live shows were filmed at Stage 36 of CBS Television City in Los Angeles. In season seven (2012), the live
shows were held at the New Jersey Performing Arts Center in Newark. From seasons eight through ten (2013 -- 15), live performances were held at Radio City Music
Hall in New York. From season eleven (2016) onwards the live shows are being held at the Dolby Theatre.
</item 95>

<item 96>
The Young and the Restless
The Young and the Restless (often abbreviated as Y&R) is an American television soap opera created by William J. Bell and Lee Phillip Bell for CBS. The show is
set in a fictionalized version of Genoa City, Wisconsin. First broadcast on March 26, 1973, "The Young and the Restless" was originally broadcast as half-hour
episodes, five times a week. The show expanded to one-hour episodes on February 4, 1980. In 2006, the series began airing encore episodes weeknights on SOAPnet
until 2013, when it moved to TVGN (now Pop). As of July 1, 2013, Pop still airs the encore episodes on weeknights. The series is also syndicated
internationally.
</item 96>

<item 97>
Taxi Orange
Taxi Orange was an alternative to the "Big Brother" reality show, quite popular in Austria. It was broadcast by the public television channel ORF. The idea,
like "Big Brother", was to lock up a group of people in a closed environment, only allowed to leave in an orange taxi, so they were still able to interact with
the world outside.
</item 97>

<item 98>
Love Around
"Love Around" was filmed entirely on location in Taiwan. Asia FM 92.7, the radio station depicted in the drama is an actual free to air radio station in Taiwan
with its headquarters and broadcasting station in Taoyuan City, Taoyuan County. The building and set used in the drama to depict the radio station is actually
an office building located at 257 Xinhu 2nd Rd., Neihu District, Taipei City, which is only a few blocks from Sanlih's broadcasting headquarters in the Neihu
District of Taipei. The resort that Zhou Zhen owns is the former "Leo Ocean Resort" now called "EHR Hotels & Resorts Yilan", located in Yilan County. The homes
of both main lead characters are located in the newly developed area of Danshui District New Taipei City.
</item 98>

<item 99>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 99>

<item 100>
The Haves and the Have Nots (TV series)
The Haves and the Have Nots Genre Soap opera Crime thriller Created by Tyler Perry Written by Tyler Perry Directed by Tyler Perry Starring Tika Sumpter Crystal
Fox Tyler Lepley Renee Lawless Aaron O'Connell Peter Parros Angela Robinson Gavin Houston Eva Tamargo John Schneider Jaclyn Betham Shari Headley Allison McAtee
Danielle Deadwyler Brett Davis Jon Chaffin Presilah Nunez Nicholas James Nick Sagar Antoinette Robertson Theme music composer Elvin Ross Country of origin
United States Original language (s) English No. of seasons 6 No. of episodes 138 (list of episodes) Production Executive producer (s) Tyler Perry Ozzie Areu
Mark E. Swinton Will Areu Camera setup Multiple camera Running time 42 minutes Production company (s) Tyler Perry Studios Release Original network Oprah Winfrey
Network Picture format 480i HDTV 1080i Original release May 28, 2013 (2013 - 05 - 28) -- present (present) External links Website Production website
</item 100>
=== END ITEM id=0b04cef64627c5af ===
