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

=== ITEM id=7b7a8c3aa59fdb4c ===
Gold sentences and facts:
Sentence 0: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina. The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in his memory.
  Fact 0.0: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark.
  Fact 0.1: Fort Hill is on the Clemson University campus in Clemson, South Carolina.
  Fact 0.2: Fort Hill was the home from 1825 to 1850 of John C. Calhoun.
  Fact 0.3: John C. Calhoun was a leading national politician of the period.
  Fact 0.4: Fort Hill is now a museum and library maintained in John C. Calhoun's memory.
Sentence 1: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed suit a couple weeks later. Kuninch did not leave the race officially until July.
  Fact 1.0: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries.
  Fact 1.1: In March's Super Tuesday, Kerry won the Minnesota caucuses.
  Fact 1.2: Dean withdrew from the race two weeks before Super Tuesday.
  Fact 1.3: Dean won his home state of Vermont.
  Fact 1.4: Edwards finished only slightly behind Kerry in Georgia.
  Fact 1.5: Edwards failed to win a single state other than South Carolina.
  Fact 1.6: Edwards chose to withdraw from the presidential race.
  Fact 1.7: Sharpton followed Edwards in withdrawing from the presidential race a couple weeks later.
  Fact 1.8: Kuninch did not leave the race officially until July.
Sentence 2: WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
  Fact 2.0: WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States.
  Fact 2.1: WEKL is licensed by the Federal Communications Commission (FCC) to Augusta, Georgia.
  Fact 2.2: WEKL broadcasts on 102.3 MHz with an ERP of 1.5 kW.
  Fact 2.3: WEKL's studios are located at the Augusta Corporate Center.
  Fact 2.4: The market's other iHeartMedia owned sister stations in Augusta are located at the Augusta Corporate Center.
  Fact 2.5: WEKL's transmitter is located in Augusta near Fort Gordon.
Sentence 3: College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
  Fact 3.0: The comparison table lists Clemson University and University of South Carolina.
  Fact 3.1: Clemson University is located in Clemson; University of South Carolina is located in Columbia.
  Fact 3.2: Clemson University has 23,406 students; University of South Carolina has 34,618 students.
  Fact 3.3: Clemson University's school colors are Clemson Orange and Regalia; University of South Carolina's are Garnet and Black.
  Fact 3.4: Clemson University's nickname is Tigers; University of South Carolina's nickname is Gamecocks.
  Fact 3.5: Clemson University's mascot is The Tiger and The Tiger Cub; University of South Carolina's mascot is Cocky.
  Fact 3.6: Clemson University has 5 national championships; University of South Carolina has 10.

Retrieved items:
<item 1>
1963 NCAA University Division Basketball Tournament
Loyola University Chicago, coached by George Ireland, won the national title with a 60 -- 58 overtime victory in the final game, over the University of
Cincinnati, coached by Ed Jucker. Art Heyman, of Duke University, was named the tournament's Most Outstanding Player. This tournament marked the last time that
a city was host to two straight Final Fours.
</item 1>

<item 2>
Longest NCAA Division I football winning streaks
In American college football the longest NCAA Division I winning streak is held by the University of Oklahoma Sooners, who won 47 consecutive games between 1953
and 1957. The longest FCS winning streak is held by the North Dakota State Bison who won 33 consecutive games between 2012 and 2014.
</item 2>

<item 3>
University of Notre Dame
The television station, NDtv, grew from one show in 2002 to a full 24-hour channel with original programming by September 2006. WSND-FM serves the student body
and larger South Bend community at 88.9 FM, offering students a chance to become involved in bringing classical music, fine arts and educational programming,
and alternative rock to the airwaves. Another radio station, WVFI, began as a partner of WSND-FM. More recently, however, WVFI has been airing independently and
is streamed on the Internet.
</item 3>

<item 4>
Missouri Western State University
Missouri Western State University was founded in 1915 as a two-year institution called St. Joseph Junior College and held courses in the original location of
Central High School at 13th and Patee. In 1933 when Central High School moved to its current location the junior college relocated to the Robidoux Polytechnic
High School building at 10th Street between Edmond and Charles. In 1917 it adopted the Griffon as its mascot.
</item 4>

<item 5>
University of Kansas
The University of Kansas (KU) is a public research university and the largest in the U.S. state of Kansas. KU branch campuses are located in the towns of
Lawrence, Wichita, Overland Park, Salina, and Kansas City, Kansas, with the main campus located in Lawrence on Mount Oread, the highest location in Lawrence.
Founded March 21, 1865, the university was opened in 1866, under a charter granted by the Kansas State Legislature in 1864 following enabling legislation passed
in 1863 under the Kansas State Constitution, adopted two years after the 1861 admission of the former Kansas Territory as the 34th state into the Union
following a very famous bloody internal civil war known as "Bleeding Kansas" during the 1850s.
</item 5>

<item 6>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 6>

<item 7>
Northwestern University
The football team plays at Ryan Field (formerly known as Dyche Stadium); the basketball, wrestling, and volleyball teams play at Welsh-Ryan Arena.
Northwestern's athletic teams are nicknamed the Wildcats. Before 1924, they were known as "The Purple" and unofficially as "The Fighting Methodists." The name
Wildcats was bestowed upon the university in 1924 by Wallace Abbey, a writer for the Chicago Daily Tribune who wrote that even in a loss to the University of
Chicago, "Football players had not come down from Evanston; wildcats would be a name better suited to [Coach Glenn] Thistletwaite's boys." The name was so
popular that university board members made "wildcats" the official nickname just months later. In 1972, the student body voted to change the official nickname
from "Wildcats" to "Purple Haze" but the new name never stuck.
</item 7>

<item 8>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 8>

<item 9>
WNDE
WNDE (1260 AM) is a Sports formatted broadcast radio station licensed to Indianapolis, Indiana, serving the Indianapolis metropolitan area. The station, which
began broadcasting in 1924, is owned and operated by iHeartMedia. The WNDE broadcast license is held by Capstar TX LLC.
</item 9>

<item 10>
Pennsylvania State University
The Pennsylvania State University (commonly referred to as Penn State or PSU) is a state - related, land - grant, doctoral university with campuses and
facilities throughout Pennsylvania. Founded in 1855, the university has a stated threefold mission of teaching, research, and public service. Its instructional
mission includes undergraduate, graduate, professional and continuing education offered through resident instruction and online delivery. Its University Park
campus, the flagship campus, lies within the Borough of State College and College Township. It has two law schools: Penn State Law, on the school's University
Park campus, and Dickinson Law, located in Carlisle, 90 miles south of State College. The College of Medicine is located in Hershey. Penn State has another 19
commonwealth campuses and 5 special mission campuses located across the state. Penn State has been labeled one of the ``Public Ivies, ''a publicly funded
university considered as providing a quality of education comparable to those of the Ivy League.
</item 10>
=== END ITEM id=7b7a8c3aa59fdb4c ===

=== ITEM id=b6c964b4c733219d ===
Gold sentences and facts:
Sentence 0: Armando "Chato" Robles (born January 9, 1978 in Guadalajara, Jalisco, Mexico) is a Mexican boxer in the Welterweight division and is the current Mexican National Light Welterweight Champion.
  Fact 0.0: Armando 'Chato' Robles was born on January 9, 1978 in Guadalajara, Jalisco, Mexico.
  Fact 0.1: Armando 'Chato' Robles is a Mexican boxer in the Welterweight division.
  Fact 0.2: Armando 'Chato' Robles is the current Mexican National Light Welterweight Champion.
Sentence 1: John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as representing Cabot's first landing site. However, alternative locations have also been proposed.
  Fact 1.0: John Cabot (Italian: Giovanni Caboto) was born around 1450 and died around 1500.
  Fact 1.1: John Cabot was a Venetian navigator and explorer.
  Fact 1.2: John Cabot's 1497 discovery of the coast of North America was made under the commission of Henry VII of England.
  Fact 1.3: John Cabot's 1497 discovery was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century.
  Fact 1.4: The Canadian and British governments both marked the 500th anniversary of Cabot's expedition.
  Fact 1.5: The Canadian and British governments both elected Cape Bonavista, Newfoundland, as representing Cabot's first landing site.
  Fact 1.6: Alternative locations for Cabot's first landing site have also been proposed.
Sentence 2: Paula Santiago (born 1969 in Guadalajara) is a Mexican mixed media artist whose works have been displayed at the Monterrey Museum of Modern Art and several galleries in Europe and North America. Most of her work stands out by being made with her own blood and hair.
  Fact 2.0: Paula Santiago was born in 1969 in Guadalajara.
  Fact 2.1: Paula Santiago is a Mexican mixed media artist.
  Fact 2.2: Paula Santiago's works have been displayed at the Monterrey Museum of Modern Art.
  Fact 2.3: Paula Santiago's works have been displayed at several galleries in Europe and North America.
  Fact 2.4: Most of Paula Santiago's work stands out by being made with her own blood and hair.
Sentence 3: Sebastian Cabot (Italian and , ; , "Gaboto" or "Cabot"; 1474 – December 1557) was an Italian explorer, likely born in the Venetian Republic. He was the son of Italian explorer John Cabot (Giovanni Caboto) and his Venetian wife Mattea.
  Fact 3.0: Sebastian Cabot is also called Gaboto or Cabot.
  Fact 3.1: Sebastian Cabot lived from 1474 to December 1557.
  Fact 3.2: Sebastian Cabot was an Italian explorer.
  Fact 3.3: Sebastian Cabot was likely born in the Venetian Republic.
  Fact 3.4: Sebastian Cabot was the son of Italian explorer John Cabot (Giovanni Caboto).
  Fact 3.5: Sebastian Cabot's mother was Mattea, the Venetian wife of John Cabot.

Retrieved items:
<item 1>
Armando Robles
Armando "Chato" Robles (born January 9, 1978 in Guadalajara, Jalisco, Mexico) is a Mexican boxer in the Welterweight division and is the current Mexican
National Light Welterweight Champion.
</item 1>

<item 2>
Thomas Cavendish
Sir Thomas Cavendish (19 September 1560 – May 1592) was an English explorer and a privateer known as "The Navigator" because he was the first who deliberately
tried to emulate Sir Francis Drake and raid the Spanish towns and ships in the Pacific and return by circumnavigating the globe. While members of Magellan's,
Loaisa's, Drake's, and Loyola's expeditions had preceded Cavendish in circumnavigating the globe, it had not been their intent at the outset. His first trip and
successful circumnavigation made him rich from captured Spanish gold, silk and treasure from the Pacific and the Philippines. His richest prize was the captured
600 ton sailing ship the Manila Galleon "Santa Ana" (also called "Santa Anna"). He was knighted by Queen Elizabeth I of England after his return. He later set
out for a second raiding and circumnavigation trip but was not as fortunate and died at sea at the age of 31.
</item 2>

<item 3>
Pedro Álvares Cabral
Pedro Álvares Cabral (European Portuguese: (ˈpeðɾu ˈaɫvɐr (ɨ) ʃ kɐˈβɾaɫ) or Brazilian Portuguese: (ˈpedɾu ˈawvaɾis kaˈbɾaw); c. 1467 or 1468 -- c. 1520) was a
Portuguese nobleman, military commander, navigator and explorer regarded as the European discoverer of Brazil. In 1500 Cabral conducted the first substantial
exploration of the northeast coast of South America and claimed it for Portugal. While details of Cabral's early life remain unclear, it is known that he came
from a minor noble family and received a good education. He was appointed to head an expedition to India in 1500, following Vasco da Gama's newly - opened route
around Africa. The undertaking had the aim of returning with valuable spices and of establishing trade relations in India -- bypassing the monopoly on the spice
trade then in the hands of Arab, Turkish and Italian merchants.
</item 3>

<item 4>
Sebastian Cabot (explorer)
Sebastian Cabot (Italian and , ; , "Gaboto" or "Cabot"; 1474 – December 1557) was an Italian explorer, likely born in the Venetian Republic. He was the son of
Italian explorer John Cabot (Giovanni Caboto) and his Venetian wife Mattea.
</item 4>

<item 5>
Exploration of North America
Italian navigator and explorer Giovanni Caboto (known in English as John Cabot) is credited with the discovery of continental North America on June 24, 1497,
under the commission of Henry VII of England. Though the exact location of his discovery remains disputed, the Canadian and United Kingdom governments' official
position is that he landed on the island of Newfoundland. The English presence through Giovanni Caboto was signaled in Juan de la Cosa's map of 1500.
</item 5>

<item 6>
Greeks
Notable Greek seafarers include people such as Pytheas of Marseilles, Scylax of Caryanda who sailed to Iberia and beyond, Nearchus, the 6th century merchant and
later monk Cosmas Indicopleustes (Cosmas who sailed to India) and the explorer of the Northwestern passage Juan de Fuca. In later times, the Romioi plied the
sea-lanes of the Mediterranean and controlled trade until an embargo imposed by the Roman Emperor on trade with the Caliphate opened the door for the later
Italian pre-eminence in trade.
</item 6>

<item 7>
Vicente Yáñez Pinzón
Vicente Yáñez Pinzón (; Palos de la Frontera, Spain, c. 1462 – after 1514) was a Spanish navigator, explorer, and "conquistador", the younger of the Pinzón
brothers. Along with his older brother, Martín Alonso Pinzón ("c." 1441 – "c." 1493), who captained the "Pinta", he sailed with Christopher Columbus on the
first voyage to the New World, in 1492, as captain of the "Niña".
</item 7>

<item 8>
David Melgueiro
David Melgueiro (Porto, ? – Porto, 1673?) is supposed to have been a Portuguese navigator and explorer. He allegedly sailed across the Northeast Passage in 1660
by travelling from Japan to Portugal through the Arctic Ocean at a time when Portuguese vessels were banned from Japan.
</item 8>

<item 9>
John Cabot
John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the
commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To
mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as
representing Cabot's first landing site. However, alternative locations have also been proposed.
</item 9>

<item 10>
Francisco de Eliza
Francisco de Eliza y Reventa (1759 – February 19, 1825) was a Spanish naval officer, navigator, and explorer. He is remembered mainly for his work in the
Pacific Northwest. He was the commandant of the Spanish post in Nootka Sound on Vancouver Island, and led or dispatched several exploration voyages in the
region, including the Strait of Juan de Fuca and the Strait of Georgia.
</item 10>
=== END ITEM id=b6c964b4c733219d ===

=== ITEM id=fa73fac90df8f0ae ===
Gold sentences and facts:
Sentence 0: James Cottriall (born 1 January 1986, Stratford upon Avon) is an English musician, currently living in Los Angeles, California. He became famous throughout Austria with the success of his first single, "Unbreakable", which spent twenty weeks in the Austrian top 40 charts in summer 2010. "Unbreakable" was nominated for the Song of the Year category at the 2010 Austrian music Amadeus Awards.
  Fact 0.0: James Cottriall was born on 1 January 1986 in Stratford upon Avon.
  Fact 0.1: James Cottriall is an English musician.
  Fact 0.2: James Cottriall currently lives in Los Angeles, California.
  Fact 0.3: James Cottriall became famous throughout Austria with the success of his first single, "Unbreakable".
  Fact 0.4: "Unbreakable" spent twenty weeks in the Austrian top 40 charts in summer 2010.
  Fact 0.5: "Unbreakable" was nominated for the Song of the Year category at the 2010 Austrian music Amadeus Awards.
Sentence 1: "Smile" is a song by English musician James Cottriall, from his second studio album "Love Is Louder". It was released in Austria as a digital download on 11 November 2011. It entered the Austrian Singles Chart at number 48, and has peaked to number 12.
  Fact 1.0: "Smile" is a song by English musician James Cottriall.
  Fact 1.1: "Smile" is from James Cottriall's second studio album "Love Is Louder".
  Fact 1.2: "Smile" was released in Austria as a digital download on 11 November 2011.
  Fact 1.3: "Smile" entered the Austrian Singles Chart at number 48.
  Fact 1.4: "Smile" has peaked to number 12.

Retrieved items:
<item 1>
The House of Smiles
The House of Smiles () is a 1991 Italian film directed by Marco Ferreri. It depicts a romance between an old man and an old woman inside a care home.
</item 1>

<item 2>
Bill Fagerbakke
William Mark Fagerbakke (/ ˈfeɪɡərbɑːki /; born October 4, 1957) is an American actor and voice actor. He is best known for his long - running roles as Patrick
Star in the animated series SpongeBob SquarePants and Michael ``Dauber ''Dybinski on the sitcom Coach. He also appeared in 12 episodes of the sitcom How I Met
Your Mother as Marshall Eriksen's father Marvin.
</item 2>

<item 3>
Bob Ross
Robert Norman Ross (October 29, 1942 -- July 4, 1995) was an American painter, art instructor, and television host. He was the creator and host of The Joy of
Painting, an instructional television program that aired from 1983 to 1994 on PBS in the United States, and also aired in Canada, Latin America, and Europe.
Ross went from being a public television personality in the 1980s and 1990s to being an Internet celebrity in the 21st century, becoming popular with fans on
YouTube and many other websites after his death.
</item 3>

<item 4>
Jamie Gold
Jamie M. Gold (born August 25, 1969) is an American television producer, a talent agent, and poker player, based in Malibu, California. He is known for winning
the 2006 World Series of Poker (WSOP) Main Event and currently divides his time between his activities as president of production for the entertainment company,
Buzznation and poker competition, primarily major tournaments. His 2006 WSOP victory is the fourth largest single payout in poker tournament history.
</item 4>

<item 5>
He Comes Up Smiling
He Comes Up Smiling is a 1918 American comedy film produced by and starring Douglas Fairbanks and directed by Allan Dwan.
</item 5>

<item 6>
Danny Jacobs (actor)
``Afro Circus / I Like to Move It, ''performing as King Julien XIII's singing voice, along with Marty (Chris Rock) (2012)
</item 6>

<item 7>
Just to See You Smile
``Just to See You Smile ''is a song written by Mark Nesler and Tony Martin, and performed by American country music artist Tim McGraw. It was released in August
1997 as the third single from McGraw's fourth studio album Everywhere. Having spent 42 weeks on the Billboard chart, it set what was then a record for being the
longest - running single on the Billboard country chart since the inception of Nielsen SoundScan in 1990. It was also the longest chart run for any country
single in the 1990s.
</item 7>

<item 8>
Dr. Devil and Mr. Hare
Dr. Devil and Mr. Hare is a Warner Bros. "Merrie Melodies" theatrical cartoon short released on March 28, 1964, starring Bugs Bunny and the Tasmanian Devil. It
was directed by Robert McKimson. It was produced by David H. DePatie. The cartoon was animated by Ted Bonnicksen, Warren Batchelder, and George Grandpré. The
cartoon was written by John Dunn.
</item 8>

<item 9>
Metal Mickey
The character of Metal Mickey first appeared on British television in the ITV children's magazine show "The Saturday Banana," produced by Southern Television in
1978. Humphrey Barclay saw Mickey on Jimmy Savile's 'Jim'll Fix It' television show. Seeing the children chatting in the marketplace with the friendly robot,
this led to the creation of the "Metal Mickey" television show. Within a month the pilot had been video-taped and shortly after this the series went live with
its first six episodes. 41 episodes were made in total, broadcast over three separate seasons between September 1980 and January 1983. The show attracted
viewing figures of around 12 million at its peak. Micky Dolenz, formerly of The Monkees pop group, was brought in to produce and direct the series along with
Nic Phillips and David Crossman.
</item 9>

<item 10>
Happy Days (TV theme)
The song was first recorded in 1974 by Jim Haas with a group of other session singers for the first two seasons. These versions of the song were used only
during the closing credits of Seasons 1 and 2, with an updated version of ``Rock Around the Clock ''by Bill Haley and His Comets used as the opening theme. The
song was re-recorded in 1975 with different lyrics for both the opening and closing credits for Seasons 3 through 10. Pratt & McClain released the song as a
single in 1976 from their album Pratt & McClain Featuring Happy Days. Bobby Arvon recorded an updated version of the song in 1983 for the opening and closing
credits of Season 11, with the same lyrics as the version used for seasons 3 - 10.
</item 10>

<item 11>
Deep Roy
Deep Roy (born Mohinder Purba; 1 December 1957), sometimes credited as Roy Deep, is a Anglo - Indian actor, stuntman, puppeteer and comedian. Due to his
diminutive size (stated by IMDB to be 4'4 ''or 132 cm), he has appeared in a number of similar - sized roles, such as the Oompa - Loompas in Charlie and the
Chocolate Factory, Keenser in Star Trek and subsequent films (``Kelvin Timeline''), and in television series such as The X-Files, Doctor Who and Eastbound &
Down.
</item 11>

<item 12>
List of oldest surviving professional wrestlers
6 Mitsuo Momota 7004252230000000000 ♠ 69 years, 21 days September 21, 1948 Most recent match took place at the Wrestle - 1 card on May 14, 2017, in Japan. 7
Yoshiaki Fujiwara 7004250050000000000 ♠ 68 years, 168 days April 27, 1949 Makes occasional appearances in Japan as of 2017. 8 Kevin Sullivan 7004248230000000000
♠ 67 years, 351 days October 26, 1949 Most recent match took place on June 9, 2017 at H2O Wrestling in Williamstown, New Jersey. 9 Jerry Lawler
7004247890000000000 ♠ 67 years, 317 days November 29, 1949 Wrestles in independent shows and is currently a color commentator for WWE. 10 Gran Hamada
7004244260000000000 ♠ 66 years, 319 days November 27, 1950 Makes occasional appearances in Japan as of 2017.
</item 12>

<item 13>
Paul Bühlmann
Paul Bühlmann (12 February 1927 – 15 July 2000) was a Swiss comedian, radio personality, and stage and film actor starring usually in Swiss German language
cinema and television and stage productions.
</item 13>

<item 14>
Smile (James Cottriall song)
"Smile" is a song by English musician James Cottriall, from his second studio album "Love Is Louder". It was released in Austria as a digital download on 11
November 2011. It entered the Austrian Singles Chart at number 48, and has peaked to number 12.
</item 14>

<item 15>
Snapper Foster
Snapper Foster is a fictional character on the CBS daytime soap opera The Young and the Restless. An original character since the show's inception, the role was
played by William Gray Espy from March 26, 1973 to July 1975, and David Hasselhoff from 1975 to May 1982. Espy briefly reprised the character from February 28,
2003 to March 5, 2003, and Hasselhoff briefly reprised the role from June 15 -- 21, 2010.
</item 15>

<item 16>
Kirk Reeves
Kirk Reeves (1956–2012), also known as "Working" Kirk Reeves, was an American street musician and entertainer best known for playing a trumpet on the west bank
bridgehead of the Hawthorne Bridge in Portland, Oregon while wearing a Mickey Mouse hat and a white suit.
</item 16>

<item 17>
The Two Sides of the Smothers Brothers
The Two Sides of the Smothers Brothers (released September 1, 1962 on Mercury Records) is the second comedy album by the Smothers Brothers. Side A (tracks 1-6)
consisted of comedy and was recorded at The Crystal Palace in St. Louis during a live performance. Side B (tracks 7-12) was recorded at the Bell Sound Studio in
New York City with a full orchestra and represented the singing side of the boys. It reached number 26 on the "Billboard" Pop Albums chart.
</item 17>

<item 18>
Stephen Trombley
Stephen Trombley (Born Star Lake, New York, 8 December 1954) is an American author, filmmaker and musician. He took British citizenship in 2003 and is a dual
national. He is president of the independent film and television production company Worldview Pictures.
</item 18>

<item 19>
Michael T. Scott
Michael T. Scott is an American comedy writer, animation director and creator of the Happy Fatties online cartoon series, which has been featured on several
notable web video sites including, YouTube, Dailymotion, Yahoo! Video, Openfilm, Animation World Network, Crackle, Aniboom, Funny or Die and Newgrounds.
</item 19>

<item 20>
Clara Morris
Clara Morris (March 17, 1849 – November 20, 1925) (her birth date is sometimes given as 1846/48) was an American actress.
</item 20>

<item 21>
Yo Yo Honey Singh
Hirdesh Singh (born 15 March 1983), better known by his stage name Yo Yo Honey Singh or Honey Singh, is an Indian music producer, Indi - pop singer and film
actor. He started as a session and recording artist, and became a Bhangra music producer. He has also begun to produce music for Bollywood films.
</item 21>

<item 22>
Amy McKenzie
Amy McKenzie (born August 2, 1959 in Appleton, Wisconsin) is an American producer, director, and actress. She is one of the founders of the New Age Vaudeville
theatre company and the Third Avenue Playhouse.
</item 22>

<item 23>
Deep Roy
Deep Roy (born Mohinder Purba; 1 December 1957), sometimes credited as Roy Deep, is a Kenyan - English actor, stuntman, puppeteer and comedian. Due to his
diminutive size (stated by IMDB to be 4'4 ''or 132 cm), he has appeared in a number of similar - sized roles, such as the Oompa - Loompas in Charlie and the
Chocolate Factory, Keenser in Star Trek and subsequent films (``Kelvin Timeline''), and in television series such as The X-Files, Doctor Who and Eastbound &
Down.
</item 23>

<item 24>
Del LaGrace Volcano
Del LaGrace Volcano (born July 26th, 1957) is a genderqueer artist, performer, and activist from California. A formally trained photographer, Del's work
includes installation, performance and film and interrogates the performance of gender on several levels, especially the performance of masculinity and
femininity.
</item 24>

<item 25>
O Sorriso do Lagarto
O Sorriso do Lagarto (The Lizard's Smile) is a Brazilian television series that first aired on Rede Globo in 1991.
</item 25>

<item 26>
Don Hassler
Don Hassler (June 6, 1929 – August 20, 2013) was an American composer, musician, and A&R representative. He is known for his membership and performances in jazz
bands and symphonic orchestras, in which he played the saxophone and bassoon. He also served in military bands for seventeen years, including as the commander
of the 63rd Infantry Division Band.
</item 26>

<item 27>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 27>

<item 28>
Joel Chasnoff
Joel Chasnoff (born December 15, 1973) is an American stand-up comedian and writer with stage and screen credits in eight countries, and author of the comic
memoir "The 188th Crybaby Brigade", about his year as a tank soldier in the Israeli Army.
</item 28>

<item 29>
Shut Up and Dance (Walk the Moon song)
The music video, a 1980s club - themed movie - style music video, was released on YouTube on October 23, 2014. It stars professional dancer Lauren Taft
alongside Petricca.
</item 29>

<item 30>
Jay Johnston
Jay Johnston (born October 22, 1968) is an American actor and comedian best known for his work as a writer and cast member on the HBO sketch comedy series "Mr.
Show" and for playing the role of Officer Jay McPherson on "The Sarah Silverman Program".
</item 30>

<item 31>
Demi's Birthday Suit
Demi's Birthday Suit, or The Suit, was a trompe-l'œil body painting by Joanne Gair photographed by Annie Leibovitz that was featured on the cover of the "Vanity
Fair" August 1992 issue to commemorate and exploit the success of Leibovitz's "More Demi Moore" cover photo of Demi Moore one year earlier. As an example of
modern body painting artwork, it raised the profile of Gair in pop culture as an artist in that genre.
</item 31>

<item 32>
Take Your Daughter to Work Day (The Office)
Michael Scott (Steve Carell) is frustrated that Take Your Daughter to Work Day will force him to tone down his office antics. Toby Flenderson (Paul Lieberstein)
and Stanley Hudson (Leslie David Baker) bring their daughters, Sasha (Delaney Ruth Farrell) and Melissa (Jazz Raycole) respectively, Kevin Malone (Brian
Baumgartner) brings his fiancée's daughter, Abby, and Meredith Palmer (Kate Flannery) brings her son, Jake (Spencer Daniels). Pam Beesly (Jenna Fischer) is
determined to befriend one child by the end of the day. She tries with Abby, who instead takes a liking to Jim. Pam watches, clearly endeared to Jim's way with
kids. Sasha walks into Michael's office and plays with his toys, and after his jokes she is quite fond of him. Melissa develops a crush on Ryan Howard (B.J.
Novak) and asks for his number, while Kelly Kapoor (Mindy Kaling) alerts Stanley that Ryan may be up to something.
</item 32>

<item 33>
Will Friedle
William Alan ``Will ''Friedle (born August 11, 1976) is an American actor and voice actor. He is best known for his comedic roles, most notably the
underachieving elder brother Eric Matthews on the long - running TV sitcom Boy Meets World from 1993 to 2000. More recently, he has voiced a number of animated
characters such as Terry McGinnis / Batman, the title character of Batman Beyond, and Ron Stoppable of Kim Possible. He voices Deadpool in Ultimate Spider - Man
and Star - Lord in the animated version of Guardians of the Galaxy, replacing Chris Cox. He also performed the voices of Doyle in The Secret Saturdays, Lion - O
in the rebooted ThunderCats series, and Blue Beetle on Batman: The Brave and the Bold. One of his most recent roles has been the speaking voice of Bumblebee in
the final episode of Transformers: Prime and the movie Transformers Prime Beast Hunters: Predacons Rising and in the sequel series Transformers: Robots in
Disguise, as well as in Transformers: Rescue Bots.
</item 33>

<item 34>
Please Smile Again
"Please Smile Again" is Namie Amuro's 17th solo single on the Avex Trax label. Although the single "Think of Me / No More Tears" (2001) was slated to be
released in December, it was pushed back until the next year making "Please Smile Again" the last single to precede her 4th studio album, "Break the Rules"
(2000). It was certified gold for 200,000 copies shipped to stores.
</item 34>

<item 35>
Our Prayer
"Our Prayer" is a wordless hymn composed by Brian Wilson for American rock band the Beach Boys. It was intended for the "Smile" album until the project was
shelved. It was then released on their 1969 album "20/20" with additional production by the Beach Boys without involvement from Wilson. As a solo artist, Wilson
rerecorded and released the piece on his 2004 version of "Smile" in medley with the 1953 doo-wop standard "Gee".
</item 35>

<item 36>
Trigger Happy!
Trigger Happy! is the sole album led by American jazz double bassist Trigger Alpert which was recorded in 1956 for the Riverside label. The album was also
issued under Zoot Sims Al Cohn and Tony Scott's names as East Coast Sounds.
</item 36>

<item 37>
Happy Birthday to You
None of the early appearances of the ``Happy Birthday to You ''lyrics included credits or copyright notices. The Summy Company registered a copyright in 1935,
crediting authors Preston Ware Orem and Mrs. R. R. Forman. In 1988, Warner / Chappell Music purchased the company owning the copyright for US $25 million, with
the value of`` Happy Birthday'' estimated at US $5 million. Based on the 1935 copyright registration, Warner claimed that the United States copyright will not
expire until 2030, and that unauthorized public performances of the song are illegal unless royalties are paid to Warner. In one specific instance in February
2010, the royalty for a single use was said to be US $700. By one estimate, the song is the highest - earning single song in history, with estimated earnings
since its creation of US $50 million. In the European Union, the copyright for the song expired on January 1, 2017.
</item 37>

<item 38>
Barbara Pittman
Barbara Pittman (April 6, 1938 – October 29, 2005) was an American singer, one of the few female singers to record at Sun Studio. As a young teenager, she
recorded some demos of songs for others. Pittman's most popular recordings include "I Need A Man" on the Sun label and "Two Young Fools In Love", released on
Sam Phillips' International label.
</item 38>

<item 39>
Neil Patrick Harris
Neil Patrick Harris (born June 15, 1973) is an American actor, comedian, magician, and singer, known primarily for his comedy roles on television and his
dramatic and musical stage roles. On television, he is known for playing the title character on Doogie Howser, M.D. (1989 -- 1993), Barney Stinson on How I Met
Your Mother (2005 -- 2014, for which he was nominated for four Emmy Awards), and Count Olaf on A Series of Unfortunate Events (2017 onward).
</item 39>

<item 40>
Pack Up Your Troubles in Your Old Kit-Bag
``Pack Up Your Troubles in Your Old Kit - Bag, and Smile, Smile, Smile ''is the full name of a World War I marching song, published in 1915 in London. It was
written by Welsh songwriter George Henry Powell under the pseudonym of`` George Asaf'', and set to music by his brother Felix Powell.
</item 40>

<item 41>
Julie Dawn Cole
Julie Dawn Cole (born 26 October 1957) is an English actress who has been active for some 40 years. She began as a child performer in what remains her best -
remembered film, 1971's Willy Wonka & the Chocolate Factory, playing the spoiled Veruca Salt. She has two children.
</item 41>

<item 42>
Jenny Slate
Jenny Sarah Slate (born March 25, 1982) is an American comedian, actress, voice actress and author, best known for her role as Donna Stern in Obvious Child, as
well as being the co-creator of the Marcel the Shell with Shoes On short films and children's book series. She is also known for being a cast member on Saturday
Night Live for the 2009 / 10 season and for her appearances in shows such as House of Lies, Married, Parks and Recreation, Bob's Burgers, Hello Ladies, Kroll
Show, and Girls.
</item 42>

<item 43>
Happy Birthday to You
None of the early appearances of the ``Happy Birthday to You ''lyrics included credits or copyright notices. The Summy Company registered a copyright in 1935,
crediting authors Preston Ware Orem and Mrs. R. R. Forman. In 1988, Warner / Chappell Music purchased the company owning the copyright for US $25 million, with
the value of`` Happy Birthday'' estimated at US $5 million. Based on the 1935 copyright registration, Warner claimed that the United States copyright will not
expire until 2030, and that unauthorized public performances of the song are illegal unless royalties are paid to Warner. In one specific instance in February
2010, these royalties were said to amount to US $700. By one estimate, the song is the highest - earning single song in history, with estimated earnings since
its creation of US $50 million. In the European Union, the copyright for the song expired on January 1, 2017.
</item 43>

<item 44>
Emmett Williams
Emmett Williams (4 April 1925 – 14 February 2007) was an American poet and visual artist. He was married to British visual artist Ann Nöel.
</item 44>

<item 45>
Ricky Wilde
Ricky Wilde (born Richard James Reginald Steven Smith, 6 November 1961, sometimes credited as Ricki Wilde) is a British songwriter, musician, record producer
and brother of singer Kim Wilde, and son of the singer and actor, Marty Wilde.
</item 45>

<item 46>
Birch Johnson
Birch "Crimson Slide" Johnson is an American trombonist. He is a first call studio trombonist, Emmy nominated composer, producer and songwriter based in New
York City. For 10 years, Birch was a member of the "Blues Brothers Band" and appeared, as an actor, in the movie "Blues Brothers 2000". He graduated from the
University of Alabama, receiving the Bachelor of Music degree. At Alabama, he studied with noted jazz educator, Steve Sample, Sr. He subsequently attended
Eastman School of Music, receiving the Master of Music degree, majoring in jazz performance.
</item 46>

<item 47>
Tim Long
Tim Long (born June 14, 1969) is a comedy writer born in Brandon, Manitoba, Canada. Tim calls Exeter, Ontario, Canada his home town and has written for "The
Simpsons", "Politically Incorrect", "Spy Magazine" and the "Late Show with David Letterman". Currently credited as a consulting producer on "The Simpsons", Long
was - until Season 20 - credited as an executive producer. His work has also recently appeared in the New York Times and The New Yorker. He also wrote the
episode "Mr Roboto" for YTV's "Mr. Young".
</item 47>

<item 48>
Roger Carel
Roger Carel (born Roger Bancharel; 14 August 1927) is a French actor and voice talent, known for his recurring film roles as Asterix, the French voice of "Star
Wars'" C-3PO, and the French voice of Winnie-the-Pooh, Piglet, and Rabbit in Winnie the Pooh. He is also dubbing David Suchet as Hercule Poirot in Agatha
Christie's Poirot. He also voiced Wally Gator, Mickey Mouse, Yogi Bear, Kermit the Frog, Heathcliff, Foghorn Leghorn, ALF and many other famous characters in
French. He was born in Paris, France.
</item 48>

<item 49>
List of oldest surviving professional wrestlers
Rank Name Sex Age Birth Notes Dory Funk Jr. 7004280100000000000 ♠ 76 years, 251 days February 3, 1941 Still wrestles in his own promotion Funking Conservatory
and various independent promotions in Japan. Great Kojika 7004275610000000000 ♠ 75 years, 167 days April 28, 1942 Still wrestles for Big Japan Pro Wrestling.
Bushwhacker Luke 7004258450000000000 ♠ 70 years, 277 days January 8, 1947 Wrestles independent shows as of 2017 Nikolai Volkoff 7004255660000000000 ♠ 69 years,
363 days October 14, 1947 Wrestled independent shows in the US and Canada as of June 2017. 5 Great Kabuki 7004252360000000000 ♠ 69 years, 34 days September 8,
1948 Most recent match took place on May 21, 2017, in Japan for All Japan Pro Wrestling.
</item 49>

<item 50>
Welcome to Pooh Corner
Welcome to Pooh Corner is a live-action/puppet television series that aired on Disney Channel, featuring the characters from the Winnie the Pooh universe
portrayed by actors in human-sized puppet suits, except Roo, who was originally a traditional puppet. The animatronic costumes used for the characters were
created by Alchemy II, Inc., headed by Ken Forsse who later created Teddy Ruxpin. The show was first aired on April 18, 1983, the day The Disney Channel was
launched. Its timeslot for its early run was at 8:30 a.m. Eastern/Pacific Time, making it the third program of The Disney Channel's 16 (later 18) hour
programming day. Reruns of the show aired on The Disney Channel until at least January 1997.
</item 50>
=== END ITEM id=fa73fac90df8f0ae ===

=== ITEM id=8c31468ee8aa484c ===
Gold sentences and facts:
Sentence 0: Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville. Previously she taught for Max the Mutt Animation School in Toronto. She will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.
  Fact 0.0: Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville.
  Fact 0.1: Turner previously taught for Max the Mutt Animation School in Toronto.
  Fact 0.2: Turner will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.
Sentence 1: Care Bears: Journey to Joke-a-lot is a 2004 children's animated feature film, produced by Nelvana Limited and released by Lions Gate Home Entertainment. Directed by Mike Fallows and written by Jeffrey Alan Schecter, this was the fourth film to star the Care Bears and their first in 17 years. This was also the first one in the franchise to be computer-animated.
  Fact 1.0: Care Bears: Journey to Joke-a-lot is a 2004 children's animated feature film.
  Fact 1.1: Care Bears: Journey to Joke-a-lot was produced by Nelvana Limited.
  Fact 1.2: Care Bears: Journey to Joke-a-lot was released by Lions Gate Home Entertainment.
  Fact 1.3: Care Bears: Journey to Joke-a-lot was directed by Mike Fallows.
  Fact 1.4: Care Bears: Journey to Joke-a-lot was written by Jeffrey Alan Schecter.
  Fact 1.5: Care Bears: Journey to Joke-a-lot was the fourth film to star the Care Bears.
  Fact 1.6: Care Bears: Journey to Joke-a-lot was the first Care Bears film in 17 years.
  Fact 1.7: Care Bears: Journey to Joke-a-lot was the first film in the Care Bears franchise to be computer-animated.
Sentence 2: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open air terminal, Gray Line Terminal.
  Fact 2.0: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada.
  Fact 2.1: The Toronto Coach Terminal is located at 610 Bay Street, in the city's Downtown.
  Fact 2.2: The Toronto Coach Terminal is owned by Toronto Coach Terminal Inc.
  Fact 2.3: Toronto Coach Terminal Inc. is a wholly owned subsidiary of the Toronto Transit Commission (TTC).
  Fact 2.4: The TTC managed the Toronto Coach Terminal directly until July 8, 2012.
  Fact 2.5: On July 8, 2012, the Toronto Coach Terminal was leased out in its entirety to bus lines Coach Canada and Greyhound Canada.
  Fact 2.6: The lease of the Toronto Coach Terminal to Coach Canada and Greyhound Canada was for $1.2 million annually.
  Fact 2.7: The Toronto Coach Terminal opened in 1931 as the Gray Coach Terminal.
  Fact 2.8: The Gray Coach Terminal was an Art Deco style terminal.
  Fact 2.9: The Gray Coach Terminal was home base for Gray Coach, an interurban bus service then owned by the TTC.
  Fact 2.10: The Gray Coach Terminal replaced an earlier open air terminal, Gray Line Terminal.

Retrieved items:
<item 1>
Stansted Transit
Stansted Transit Buses Ltd was a bus operating company based in Braintree, with an outstation at Saffron Walden, United Kingdom.
</item 1>

<item 2>
Care Bears: Journey to Joke-a-lot
Care Bears: Journey to Joke-a-lot is a 2004 children's animated feature film, produced by Nelvana Limited and released by Lions Gate Home Entertainment.
Directed by Mike Fallows and written by Jeffrey Alan Schecter, this was the fourth film to star the Care Bears and their first in 17 years. This was also the
first one in the franchise to be computer-animated.
</item 2>

<item 3>
Build-A-Bear Workshop
Build - A-Bear Workshop was founded by Maxine Clark in 1997, with its first store in the Saint Louis Galleria. By 2010, the store had sold over 50 million bears
and had over 400 stores in operation worldwide in Australia, Bahrain, Canada, Denmark, Germany, Ireland, Japan, Kuwait, Mexico, Norway, Qatar, Singapore, South
Africa, Sweden, Thailand, Turkey, the United Arab Emirates, and the United Kingdom. The chain also originally had at least one store in Brazil and one in Oman,
but both have since closed for reasons undisclosed.
</item 3>

<item 4>
New York City
New York City's public bus fleet is the largest in North America, and the Port Authority Bus Terminal, the main intercity bus terminal of the city, serves 7,000
buses and 200,000 commuters daily, making it the busiest bus station in the world.
</item 4>

<item 5>
Toronto Coach Terminal
The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's
Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station
directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as
the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open
air terminal, Gray Line Terminal.
</item 5>

<item 6>
Philadelphia
Philadelphia is also a major hub for Greyhound Lines, which operates 24-hour service to points east of the Mississippi River. Most of Greyhound's services in
Philadelphia operate to/from the Philadelphia Greyhound Terminal, located at 1001 Filbert Street in Center City Philadelphia. In 2006, the Philadelphia
Greyhound Terminal was the second busiest Greyhound terminal in the United States, after the Port Authority Bus Terminal in New York. Besides Greyhound, six
other bus operators provide service to the Center City Greyhound terminal: Bieber Tourways, Capitol Trailways, Martz Trailways, Peter Pan Bus Lines, Susquehanna
Trailways, and the bus division for New Jersey Transit. Other services include Megabus and Bolt Bus.
</item 6>

<item 7>
Bussen Trafikkselskap
Bussen Trafikkselskap was a Norwegian bus company that operated the "yellow" city bus in Kristiansand and surrounding areas Vennesla, Søgne and Songdalen. The
company had about 300 employees and operates on contract with Vest-Agder Kollektivtrafikk. Nettbuss Sør (blue buses) took over the local buses in Kristiansand
01.01.2011.
</item 7>

<item 8>
Vaughan Mills Terminal
Vaughan Mills Terminal is a transit terminal in York Region, Ontario, Canada, at 1 Bass Pro Mills Drive, near the northeast corridor of Vaughan Mills and the
intersection of Rutherford Road and Jane Street in Vaughan, Ontario. As of 2017, oneRide ticket machines are installed at this terminal.
</item 8>

<item 9>
Kipling GO Station
Kipling GO Station is a GO Transit railway station along the Milton line rail corridor in the Greater Toronto Area, Ontario, Canada. It is located at 27 St.
Albans Road in the Islington-City Centre West neighbourhood of Toronto (formerly Etobicoke), near Dundas Street. It is connected to the TTC's Kipling station on
the Bloor-Danforth subway line which is right underneath it.
</item 9>

<item 10>
Hotels in Toronto
Hotels in Toronto have been some of the most prominent buildings in the city and the hotel industry is one of the city's most important. The Greater Toronto
Area has 183 hotels with a total of almost 36,000 rooms. In 2010, there were 8.9 million room nights sold. Toronto is a popular tourist destination, with it
having the 6th highest room occupancy rate in North America, but about two thirds of rooms are taken by commercial, government, or convention travellers.
</item 10>
=== END ITEM id=8c31468ee8aa484c ===

=== ITEM id=cac92fa0773e74f7 ===
Gold sentences and facts:
Sentence 0: Born in Dickson County, Tennessee, he later moved to Clarksville, Arkansas and established a law practice. He was admitted to the bar in 1841 and was one of the first attorneys in Johnson County. From 1853 to 1858 he was a circuit judge for the Fourth Judicial Circuit of Arkansas. In 1858 he served as a justice of the Arkansas Supreme Court, a position he resigned in 1860. Batson as a delegate to Arkansas Secession Convention prior to the Civil War in 1861 and voted for secession. During the American Civil War, he represented the First Congressional District of northwest Arkansas in the First Confederate Congress and the Second Confederate Congress House of Representatives. Batson defeated well known Arkansas politician Hugh French Thomason to win election in November 1861.
  Fact 0.0: Batson was born in Dickson County, Tennessee.
  Fact 0.1: Batson later moved to Clarksville, Arkansas.
  Fact 0.2: Batson established a law practice.
  Fact 0.3: Batson was admitted to the bar in 1841.
  Fact 0.4: Batson was one of the first attorneys in Johnson County.
  Fact 0.5: From 1853 to 1858, Batson was a circuit judge for the Fourth Judicial Circuit of Arkansas.
  Fact 0.6: In 1858, Batson served as a justice of the Arkansas Supreme Court.
  Fact 0.7: Batson resigned from the Arkansas Supreme Court position in 1860.
  Fact 0.8: Batson was a delegate to the Arkansas Secession Convention prior to the Civil War in 1861.
  Fact 0.9: Batson voted for secession.
  Fact 0.10: During the American Civil War, Batson represented the First Congressional District of northwest Arkansas in the First Confederate Congress.
  Fact 0.11: During the American Civil War, Batson represented the First Congressional District of northwest Arkansas in the Second Confederate Congress House of Representatives.
  Fact 0.12: Batson defeated Hugh French Thomason to win election in November 1861.
  Fact 0.13: Hugh French Thomason was a well known Arkansas politician.
Sentence 1: The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755 residents.
  Fact 1.0: The capital of Tennessee is Nashville.
  Fact 1.1: Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past.
  Fact 1.2: Memphis has the largest population of any city in the state.
  Fact 1.3: Nashville's 13-county metropolitan area has been the state's largest since c. 1990.
  Fact 1.4: Chattanooga and Knoxville are both in the eastern part of the state near the Great Smoky Mountains.
  Fact 1.5: Chattanooga and Knoxville each has approximately one-third of the population of Memphis or Nashville.
  Fact 1.6: The city of Clarksville is a fifth significant population center.
  Fact 1.7: Clarksville is some 45 miles (72 km) northwest of Nashville.
  Fact 1.8: Murfreesboro is the sixth-largest city in Tennessee.
  Fact 1.9: Murfreesboro consists of some 108,755 residents.

Retrieved items:
<item 1>
Nolensville, Tennessee
Nolensville is a town in Williamson County, Tennessee. The population was 5,861 at the 2010 census. It was established in 1797 by William Nolen, a veteran of
the American Revolutionary War. Located in Middle Tennessee, it is about 22 miles southeast of Nashville, Tennessee. The town was re-incorporated in 1996.
</item 1>

<item 2>
Arcadia, Tennessee
Arcadia is an unincorporated community located in Sullivan County, Tennessee, just outside Kingsport's eastern city limits. Arcadia, originally known as the
Reedy Creek Settlement, was one of the earliest settlements in present-day Tennessee. Daniel Boone's Wilderness Road ran through this community in 1775. Arcadia
is listed in the National Register of Historical Places which includes the Thomas Fain Plantation. Thomas Fain named his plantation "Arcadia" to which the
surrounding community became known. Arcadia is part of the Kingsport–Bristol (TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the
Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the Tri-Cities region.
</item 2>

<item 3>
Snoma Finnish Cemetery
The Snoma Finnish Cemetery is a cemetery located about 3.5 miles southeast of Fruitdale, in Butte County, South Dakota, United States. In 1885, a small Finnish
community called Snoma was founded nearby, and the residents built the cemetery. It was added to the National Register of Historical Places on November 13,
1985.
</item 3>

<item 4>
Nickelsville, Virginia
Nickelsville is a town in Scott County, Virginia, United States. The population was 383 at the 2010 census. It is part of the Kingsport–Bristol (TN)–Bristol
(VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the
"Tri-Cities" region.
</item 4>

<item 5>
Nashville metropolitan area
The Mid-State Nashville - Davidson -- Murfreesboro -- Franklin, TN, Metropolitan Statistical Area Country United States State (s) Tennessee Largest city
Nashville Other cities Murfreesboro, Franklin Area Total 7,484 sq mi (19,380 km) Highest elevation 2,092 ft (638 m) Lowest elevation 359 ft (109 m) Population
(2016 est.) Total 1,865,298 Rank 36th in the U.S. Density 240 / sq mi (106 / km)
</item 5>

<item 6>
Chattanooga, Tennessee
Chattanooga is a city in the U.S. state of Tennessee, with a population of 177,571 in 2016. The fourth - largest Tennessee city, it is the seat of Hamilton
County. Located in southeastern Tennessee, on the Tennessee River, served by multiple railroads and Interstate highways, Chattanooga is a transit hub.
Chattanooga lies 120 miles (190 km) northwest of Atlanta, Georgia, 120 miles (190 km) southwest of Knoxville, Tennessee, 135 miles (217 km) southeast of
Nashville, Tennessee, 120 miles (190 km) northeast of Huntsville, Alabama, and 148 miles (238 km) northeast of Birmingham, Alabama.
</item 6>

<item 7>
Baskin, Louisiana
Baskin is a village in Franklin Parish, Louisiana, United States. The population was 254 at the 2010 census, up from 188 in 2000. Baskin is located north of the
parish seat of Winnsboro.
</item 7>

<item 8>
Batson, Texas
Batson is an unincorporated community located on State Highway 105 in southwestern Hardin County, Texas, United States. It is part of the Beaumont–Port Arthur
Metropolitan Statistical Area.
</item 8>

<item 9>
Gleason, Tennessee
Gleason is a town in Weakley County, Tennessee, United States. The population was 1,375 at the 2017 census. The city also holds the annual Tater Town Parade and
festival in the fall, and the Hometown Christmas event in the winter. The Ladies High School basketball team, the Lady Bulldogs, has won the State Championship
on three separate occasions, in 1992, 1999 and 2007.
</item 9>

<item 10>
Tennessee
Stretching west from the Blue Ridge for approximately 55 miles (89 km) is the Ridge and Valley region, in which numerous tributaries join to form the Tennessee
River in the Tennessee Valley. This area of Tennessee is covered by fertile valleys separated by wooded ridges, such as Bays Mountain and Clinch Mountain. The
western section of the Tennessee Valley, where the depressions become broader and the ridges become lower, is called the Great Valley. In this valley are
numerous towns and two of the region's three urban areas, Knoxville, the 3rd largest city in the state, and Chattanooga, the 4th largest city in the state. The
third urban area, the Tri-Cities, comprising Bristol, Johnson City, and Kingsport and their environs, is located to the northeast of Knoxville.
</item 10>

<item 11>
Catlettsburg, Tennessee
Catlettsburg is an unincorporated community in Sevier County, Tennessee, United States. It is accessible via Tennessee Route 66 and Tennessee Secondary Primary
Route 338, north of downtown Sevierville.
</item 11>

<item 12>
State Line Mob
The State Line Mob was an association of criminal elements that operated in the 1950s and 1960s at the Mississippi–Tennessee state line in Alcorn County,
Mississippi, and McNairy County, Tennessee, along U.S. Route 45. The State Line Mob was involved in bootlegging, gambling, prostitution, tourist fleecing,
robbery, and murder. A few of the members were from Phenix City, Alabama, having been displaced from that town when martial law was declared by the Governor and
the Alabama National Guard attempted to clean the town up.
</item 12>

<item 13>
Aeson
During Jason's absence, Pelias intended to kill Aeson. However, Aeson committed suicide by drinking bull's blood. His wife killed herself as well, and Pelias
murdered their infant son Promachus.
</item 13>

<item 14>
J. Percy Priest Dam
J. Percy Priest Dam is a dam in north central Tennessee at river mile 6.8 of the Stones River, a tributary of the Cumberland. It is located about ten miles
(16 km) east of downtown Nashville. The reservoir behind the dam is Percy Priest Lake. It is one of four major flood control reservoirs for the Cumberland; the
others being Wolf Creek Dam, Dale Hollow Dam, and Center Hill Dam.
</item 14>

<item 15>
Devil's Courthouse
Devil's Courthouse is a mountain in the Appalachian Mountains of western North Carolina in the United States of America. The mountain is located at the Western
edge of the Pisgah National Forest about 10 miles (16 kilometers) northwest of Brevard and 28 miles (45 kilometers) southwest of Asheville. Located at milepost
422.4 (kilometer 679.8 km) of the Blue Ridge Parkway, the Devil's Courthouse has a moderate/strenuous trail climbing a half mile to its peak where panoramic
views can be seen.
</item 15>

<item 16>
Tennessee
Tennessee (i/tɛnᵻˈsiː/) (Cherokee: ᏔᎾᏏ, Tanasi) is a state located in the southeastern United States. Tennessee is the 36th largest and the 17th most populous
of the 50 United States. Tennessee is bordered by Kentucky and Virginia to the north, North Carolina to the east, Georgia, Alabama, and Mississippi to the
south, and Arkansas and Missouri to the west. The Appalachian Mountains dominate the eastern part of the state, and the Mississippi River forms the state's
western border. Tennessee's capital and second largest city is Nashville, which has a population of 601,222. Memphis is the state's largest city, with a
population of 653,450.
</item 16>

<item 17>
Tennessee
The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any
city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of
the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth
significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755
residents.
</item 17>

<item 18>
Tennessee
Capital punishment has existed in Tennessee at various times since statehood. Before 1913 the method of execution was hanging. From 1913 to 1915 there was a
hiatus on executions but they were reinstated in 1916 when electrocution became the new method. From 1972 to 1978, after the Supreme Court ruled (Furman v.
Georgia) capital punishment unconstitutional, there were no further executions. Capital punishment was restarted in 1978, although those prisoners awaiting
execution between 1960 and 1978 had their sentences mostly commuted to life in prison. From 1916 to 1960 the state executed 125 inmates. For a variety of
reasons there were no further executions until 2000. Since 2000, Tennessee has executed six prisoners and has 73 prisoners on death row (as of April 2015).
</item 18>

<item 19>
Hadashville, Manitoba
Hadashville is a small community in eastern Manitoba, Canada. It is located about 100 kilometres east of Winnipeg on Highway 11, 2 miles north of the
Trans-Canada Highway. Hadashville is located in the Whitemouth River watershed north of the Sandilands Provincial Forest. Administratively, it is part of the
Rural Municipality of Reynolds. It has sandy soil, many farms, and is surrounded by the boreal forest. This Whitemouth River area is very close to the western
edge of the Canadian Shield, and just north of the United States border.
</item 19>

<item 20>
Felix Ives Batson
Born in Dickson County, Tennessee, he later moved to Clarksville, Arkansas and established a law practice. He was admitted to the bar in 1841 and was one of the
first attorneys in Johnson County. From 1853 to 1858 he was a circuit judge for the Fourth Judicial Circuit of Arkansas. In 1858 he served as a justice of the
Arkansas Supreme Court, a position he resigned in 1860. Batson as a delegate to Arkansas Secession Convention prior to the Civil War in 1861 and voted for
secession. During the American Civil War, he represented the First Congressional District of northwest Arkansas in the First Confederate Congress and the Second
Confederate Congress House of Representatives. Batson defeated well known Arkansas politician Hugh French Thomason to win election in November 1861.
</item 20>
=== END ITEM id=cac92fa0773e74f7 ===
