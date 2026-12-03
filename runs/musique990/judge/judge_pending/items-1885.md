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

=== ITEM id=04a3ff252767f200 ===
Gold sentences and facts:
Sentence 0: The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei, which is the Bruneian version of the NBC reality television series The Biggest Loser. This season called Lose It All because this is the biggest show of this Brunei's series and to prove to people for keep losing weight weather on the ranch or outside the ranch. This season premiered March 13, 2012. This season introduce the new trainer, Cristine Phoebe for replacing Juliana Mikael which not return for her third season.
  Fact 0.0: The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei.
  Fact 0.1: The Biggest Loser Brunei is the Bruneian version of the NBC reality television series The Biggest Loser.
  Fact 0.2: The season is called Lose It All because it is the biggest show of Brunei's series.
  Fact 0.3: The season aims to prove to people that they should keep losing weight, whether on the ranch or outside the ranch.
  Fact 0.4: The season premiered March 13, 2012.
  Fact 0.5: The season introduced the new trainer Cristine Phoebe.
  Fact 0.6: Cristine Phoebe replaced Juliana Mikael.
  Fact 0.7: Juliana Mikael did not return for her third season.
Sentence 1: Lumapas is a mukim in the Brunei-Muara district of Brunei. It is located in the south of the Brunei-Muara district, bordering the water village mukims and Mukim Kianggeh to the north, Mukim Kota Batu and Pulau Berambang (Kota Batu) to the north and east, Limbang, Sarawak (Malaysia) to the east and south, Mukim Pengkalan Batu to the west and Mukim Kilanas to the west and north.
  Fact 1.0: Lumapas is a mukim in the Brunei-Muara district of Brunei.
  Fact 1.1: Lumapas is located in the south of the Brunei-Muara district.
  Fact 1.2: Lumapas borders the water village mukims to the north.
  Fact 1.3: Lumapas borders Mukim Kianggeh to the north.
  Fact 1.4: Lumapas borders Mukim Kota Batu to the north and east.
  Fact 1.5: Lumapas borders Pulau Berambang (Kota Batu) to the north and east.
  Fact 1.6: Lumapas borders Limbang, Sarawak (Malaysia), to the east and south.
  Fact 1.7: Lumapas borders Mukim Pengkalan Batu to the west.
  Fact 1.8: Lumapas borders Mukim Kilanas to the west and north.
Sentence 2: Soft rock reached its commercial peak in the mid-to-late 1970s with acts such as Toto, England Dan & John Ford Coley, Air Supply, Seals and Crofts, America and the reformed Fleetwood Mac, whose Rumours (1977) was the best-selling album of the decade. By 1977, some radio stations, like New York's WTFM and NBC-owned WYNY, had switched to an all-soft rock format. By the 1980s, tastes had changed and radio formats reflected this change, including musical artists such as Journey. Walter Sabo and his team at NBC brought in major personalities from the AM Band to the FM Band taking the format from a background to a foreground listening experience. The addition of major radio stars such as Dan Daniel, Steve O'Brien, Dick Summers, Don Bleu and Tom Parker made it possible to fully monetize the format and provide the foundation for financial success enjoyed to this day
  Fact 2.0: Soft rock reached its commercial peak in the mid-to-late 1970s.
  Fact 2.1: Toto was a soft rock act at its commercial peak in the mid-to-late 1970s.
  Fact 2.2: England Dan & John Ford Coley was a soft rock act at its commercial peak in the mid-to-late 1970s.
  Fact 2.3: Air Supply was a soft rock act at its commercial peak in the mid-to-late 1970s.
  Fact 2.4: Seals and Crofts was a soft rock act at its commercial peak in the mid-to-late 1970s.
  Fact 2.5: America was a soft rock act at its commercial peak in the mid-to-late 1970s.
  Fact 2.6: The reformed Fleetwood Mac was a soft rock act at its commercial peak in the mid-to-late 1970s.
  Fact 2.7: Fleetwood Mac's Rumours (1977) was the best-selling album of the decade.
  Fact 2.8: By 1977, some radio stations, like New York's WTFM, had switched to an all-soft rock format.
  Fact 2.9: By 1977, NBC-owned WYNY had switched to an all-soft rock format.
  Fact 2.10: By the 1980s, tastes had changed and radio formats reflected this change.
  Fact 2.11: Journey was among the musical artists reflecting the changed radio formats of the 1980s.
  Fact 2.12: Walter Sabo and his team at NBC brought in major personalities from the AM Band to the FM Band.
  Fact 2.13: Walter Sabo's team took the format from a background to a foreground listening experience.
  Fact 2.14: Dan Daniel, Steve O'Brien, Dick Summers, Don Bleu, and Tom Parker are major radio stars.
  Fact 2.15: The addition of these major radio stars made it possible to fully monetize the format.
  Fact 2.16: The addition of these major radio stars provided the foundation for financial success enjoyed to this day.

Retrieved items:
<item 1>
List of 24 characters
Teri Bauer 24 character Leslie Hope as Teri Bauer First appearance Day 1 -- Episode 1 Last appearance Day 1 -- Episode 24 Portrayed by Leslie Hope Days
Information Spouse (s) Jack Bauer Children Kim Bauer
</item 1>

<item 2>
Who's the Boss?
By the fall of 1990, with Samantha beginning college and Jonathan in high school, Who's the Boss?, like other series getting on in years, added a new younger
cast member. Producers brought in five - year - old Billy (Jonathan Halyalkar), a kid from the Micellis' old Brooklyn neighborhood, whose grandmother left Billy
in Tony's care. He moved in with the Bower family in season 7. Billy was a comic foil to Tony, but also attempted to get into the mix in other characters'
storylines. He only lasted that season, however. In the E! True Hollywood Story about the series, Katherine Helmond remarked that Halyalkar was a gifted
performer, but had difficulty catching up to the pace of the acting and timing the senior cast members had long established with each other. He was written out
of the show at the end of the season. In the beginning of season 8, it was briefly explained that Billy had gone to live with another foster family.
</item 2>

<item 3>
Winners & Losers
Winners & Losers is an Australian television drama series first broadcast on the Seven Network on 22 March 2011. It was created by the producers of "Packed to
the Rafters" and is aired in the show's former time slot. "Winners & Losers" focuses on the lives of four women living in Melbourne, after they win a large
amount of money in the Oz Lotto. Seven renewed "Winners & Losers" for a second season in July 2011 and it began airing from 26 June 2012. Two months later, it
was announced the series had been renewed for a third season. A fourth season was confirmed on 19 December 2013. A fifth season was confirmed on 3 December
2014.
</item 3>

<item 4>
Tammy Leitner
Tamara Leitner (born July 3, 1972 in San Diego, California) is an investigative TV reporter and former reality television contestant.
</item 4>

<item 5>
Million Dollar Baby
Margo Martindale as Earline Fitzgerald, Maggie's selfish mother. Riki Lindhome as Mardell Fitzgerald, Maggie's welfare - cheating sister. Michael Peña as Omar,
a boxer and Shawrelle's best friend. Benito Martinez as Billie's manager Grant L. Roberts as Billie's cut man, (trainer) trained Hilary Swank off screen for her
Academy Award - winning role Bruce MacVittie as Mickey Mack, a rival of Dunn. David Powledge as Counterman at Diner Joe D'Angerio as Cut Man Aaron Stretch as
Himself Don Familton as Ring Announcer
</item 5>

<item 6>
Jacoby Shaddix
Shaddix served as the host of the MTV show "Scarred" for the entirety of the show's cycle, presenting both seasons and all 20 episodes of the show, which
spanned from April 10 to September 18, 2007. Shaddix would ultimately leave the show due to touring demands with Papa Roach. The name of the show was based on
the Papa Roach song "Scars".
</item 6>

<item 7>
Earl Pomerantz
Earl Pomerantz (born February 4, 1945 in Toronto, Ontario, Canada) is best known for his work as a television script writer. Pomerantz created the network
television series "Major Dad", "Family Man" and "Best of the West", and wrote scripts for such shows as "The Mary Tyler Moore Show", "The Bob Newhart Show",
"Taxi", "Cheers", "Newhart", "The Cosby Show" and "Major Dad". He has won two Primetime Emmy Awards, a Writers Guild of America Award, the Humanitas Prize and a
CableACE Award.
</item 7>

<item 8>
Cheryl Heuton
Cheryl Heuton is an American television writer and producer. Along with her husband and writing partner Nicolas Falacci, she co-created the television series
"Numb3rs" (2005). The couple created the show, a mathematics-centered departure from standard-fare Hollywood programming, to combat anti-intellectualism.
Falacci and Heuton were awarded the Carl Sagan Award for Public Understanding of Science in 2005 and, with "Numb3rs", the National Science Board′s Public
Service Award in 2007. Heuton and Falacci also co-wrote the TV movie "The Arrangement" (2013), an adaptation of Elmore Leonard’s story “When the Women Come Out
to Dance.”
</item 8>

<item 9>
My Dad Is Better than Your Dad
My Dad Is Better than Your Dad was a reality sports TV show on NBC that premiered on February 18, 2008. The show was produced by Mark Burnett, producer of other
shows like "Survivor", "The Apprentice", and "Are You Smarter Than a 5th Grader?", and was hosted by actor Dan Cortese. Four teams of children and their fathers
competed in each episode, with the winning team having the chance to win up to $50,000.
</item 9>

<item 10>
WZRO-LP
WZRO-LP (93.1 FM) was a radio station formerly licensed to Suwannee, Florida, United States. The station was owned by Suwannee River Fishing Association.
</item 10>

<item 11>
Ali Vincent
Alison "Ali" Vincent is the winner of the of the fitness reality television show "The Biggest Loser", which aired in early 2008. Vincent's in-competition weight
loss of 112 pounds earned her a $250,000 prize, and the first win by a female of a United States "The Biggest Loser" season. Vincent is to be featured as a
spokeswoman in print and television advertisements for fitness center chain 24 Hour Fitness, Biggest Loser ProteinG manufactured by Designer Whey and Infinity
Insurance.
</item 11>

<item 12>
Miles Straume
Miles Straume is a fictional character played by Ken Leung on the ABC television series "Lost". Miles is introduced early in the fourth season as a hotheaded
and sarcastic medium as a crew member aboard the freighter called the "Kahana" that is offshore the island where most of "Lost" takes place. Miles arrives on
the island and is eventually taken captive by John Locke (played by Terry O'Quinn), who suspects that those on the freighter are there to harm his fellow crash
survivors of Oceanic Airlines Flight 815 and expose the island to the general public. Miles is on a mission to obtain Ben Linus (Michael Emerson); instead, he
tries to cut a deal with Ben to lie to Miles's employer Charles Widmore (Alan Dale) that Ben is dead.
</item 12>

<item 13>
Bigg Boss
Bigg Boss is a Hindi (Bollywood) adaption of Big Brother created in Netherlands by John de Mol Jr., largely based on the Celebrity Big Brother model owned by
the Endemol Shine Group. The show was named Bigg Boss and a house was constructed for the purpose of the show at Lonavla in Maharashtra. Bigg Boss debuted on
television in 2006 through Sony Entertainment Television with Arshad Warsi as the host. The show gained popularity after Shilpa Shetty emerged as the winner in
Celebrity Big Brother 5 (UK) and replaced Warsi as the host in the second season of Bigg Boss. From the second season, the show has moved to Viacom 18's Colors.
</item 13>

<item 14>
Murphy Brown
In the show's 1991 -- 92 season, Murphy became pregnant. When her baby's father (ex-husband and current underground radical Jake Lowenstein) expressed his
unwillingness to give up his own lifestyle to be a parent, Murphy chose to have the child and raise it alone. Another major fiction - reality blending came at
Murphy's baby shower: the invited guests were journalists Katie Couric, Joan Lunden, Paula Zahn, Mary Alice Williams and Faith Daniels, who treated the
fictional Murphy and Corky as friends and peers.
</item 14>

<item 15>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 15>

<item 16>
WOLR
WOLR (91.3 FM) is a Christian contemporary music formatted radio station licensed to serve the community of Lake City, Florida, United States. The station's
broadcast license is held by Faith Radio Network, Inc.
</item 16>

<item 17>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 17>

<item 18>
Tim Long
Tim Long (born June 14, 1969) is a comedy writer born in Brandon, Manitoba, Canada. Tim calls Exeter, Ontario, Canada his home town and has written for "The
Simpsons", "Politically Incorrect", "Spy Magazine" and the "Late Show with David Letterman". Currently credited as a consulting producer on "The Simpsons", Long
was - until Season 20 - credited as an executive producer. His work has also recently appeared in the New York Times and The New Yorker. He also wrote the
episode "Mr Roboto" for YTV's "Mr. Young".
</item 18>

<item 19>
In Real Life (band)
The 10 - episode season began with 30 young male vocalists competing to become a member of the new five - piece boy band. Each week, the boys would rotate into
different groups and perform, at the end, the ``architects ''would put either two or three boys up for elimination and through live voting, a boy would be saved
by America. At the end of the season, the final five remaining boys would form the boy band and receive a recording contract with Hollywood Records After a 24 -
hour voting period the week before, it was announced at the final live show on August 24, 2017 that Tutton, Perez, Ramos, Calderon, and Conor were the winning
members and formed In Real Life. There, they premiered their debut single,`` Eyes Closed''. In Real Life performed live on Total Request Live in November 2017,
Good Morning America in December 2017, on Live with Kelly and Ryan and Jimmy Kimmel Live in February 2018, and performed ``How Badly ''on Despierta América in
April 2018. In 2018, the band released the singles`` Tattoo (How 'Bout You)'' and ``How Badly ''.
</item 19>

<item 20>
KLAG
KLAG (91.7 FM) is a radio station licensed to serve Alamogordo, New Mexico. The station is owned by Educational Media Foundation. It airs an adult contemporary
Christian music format.
</item 20>

<item 21>
Big Brother 19 (American season)
Following Mark's eviction, the HouseGuests were splattered in the Everyone's A Wiener Head of Household competition. In this competition, HouseGuests must brace
themselves with handholds and footholds inside their hot dog bun. The last HouseGuest standing will be the new Head of Household. Jason was the winner. For
being the first two people to drop in the Head of Household competition, Kevin and Matt became Have - Nots for the week. On Day 66, the Tree of Temptation
turned red. However, nobody accepted the temptation. On Day 66, Jason nominated Matt and Raven, with Matt as the target. On Day 67, Jason, Matt, Raven, Josh,
Paul, and Kevin went on the lookout in the Hide and Go Veto Power of Veto competition. In this competition, HouseGuests had three minutes to individually hide
their locked veto card in the House. Then, one at a time, HouseGuests entered the House and had one minute to attempt to find a veto card.
</item 21>

<item 22>
Michael T. Scott
Michael T. Scott is an American comedy writer, animation director and creator of the Happy Fatties online cartoon series, which has been featured on several
notable web video sites including, YouTube, Dailymotion, Yahoo! Video, Openfilm, Animation World Network, Crackle, Aniboom, Funny or Die and Newgrounds.
</item 22>

<item 23>
New York Giants Radio Network
The New York Giants Radio Network is a broadcast radio network based in New York City, the official radio broadcaster of the New York Giants. The network's
radio broadcasts are currently flagshipped at WFAN, a station owned by CBS Radio. Overflow radio casts air on WCBS, WFAN's corporate sibling
</item 23>

<item 24>
KTRP (AM)
KTRP (1450 AM) is a radio station licensed to serve the community of Notus, Idaho, United States. The station is owned by Centro Familiar Cristiano. KTRP is
silent .
</item 24>

<item 25>
WLUJ
WLUJ is a Christian radio station licensed to Springfield, Illinois, broadcasting on 89.7 MHz FM. The station is owned by Cornerstone Community Radio.
</item 25>

<item 26>
Richard Hatch (Survivor contestant)
Richard Holman Hatch Jr (born April 8, 1961) is an American former reality television contestant. In 2000, he won the first season of the CBS reality series
Survivor. He was a contestant on a subsequent All - Stars season of Survivor, on one season of Celebrity Apprentice, and on one season of The Biggest Loser.
</item 26>

<item 27>
KFRU
KFRU (1400 AM) is a radio station located in Columbia, Missouri, broadcasting with 1 kW of power. Its programming format consists primarily of news, talk and
sports. The station is licensed to Cumulus Media.
</item 27>

<item 28>
The Biggest Loser (season 5)
The Biggest Loser: Couples is the fifth season of the NBC reality television series "The Biggest Loser". The fifth season premiered on January 1, 2008 with ten
overweight couples competing for a cash prize of $250,000. This season featured Alison Sweeney as the host, with trainers Bob Harper and Jillian Michaels; all
three returning from season four.
</item 28>

<item 29>
Lost (TV series)
For example, scenes set in a Sydney Airport were filmed at the Hawaii Convention Center, while a World War II-era bunker was used as both an Iraqi Republican
Guard installation and a Dharma Initiative research station. Scenes set in Germany during the winter were filmed at the Bernice P. Bishop Museum, with crushed
ice scattered everywhere to create snow and Russian storeshop and automobile signs on the street. Several scenes in the Season 3 finale, "Through the Looking
Glass", were shot in Los Angeles, including a hospital set borrowed from Grey's Anatomy. Two scenes during season four were filmed in London because Alan Dale,
who portrays Widmore, was at the time performing in the musical Spamalot and was unable to travel to Hawaii. Extensive archives of filming locations are tracked
at a repository at the Lost Virtual Tour.
</item 29>

<item 30>
Jesse Stone: Lost in Paradise
Tom Selleck as Jesse Stone Mackenzie Foy as Jenny Luke Perry as Richard, the ``Boston Ripper ''Leslie Hope as Lt. Sydney Greenstreet William Devane as Dr. Dix
William Sadler as Gino Fish Amelia Rose Blaire as Charlotte / Amelia Hope Gloria Reuben as Thelma Gleffey Al Sapienza as Bruce Davies Tara Yelland as Mavis
Davies Alex Carter as Detective Dan Leary Christine Tizzard as Amanda Kohl Sudduth as Luther`` Suitcase'' Simpson Kerri Smith as Sister Mary John Ned the Dog as
Steve
</item 30>

<item 31>
Len Turner
Len Turner is a former news anchor and reporter who appeared regularly on American local television stations from 1990-2008. From 2006-2008, he was an anchor
and a reporter for News 12 New Jersey, a 24-hour all news channel in the New York City metropolitan area. From 2005-2006, he was a reporter for WTXF, the Fox
Broadcasting station in Philadelphia. In 2005, he received an Emmy Award for coverage of spot news from the National Academy of Television Arts and Sciences. He
also has appeared on the following U.S. television stations: KTVI, St. Louis, WPTV-TV West Palm Beach, Florida, WEAR-TV Pensacola, Florida and WUFT-TV
Gainesville, Florida. His work has appeared on the following national networks: CNN, CNN Headline News, CNN.com, The Weather Channel, Fox News Channel, MSNBC.
His work has appeared on local broadcast stations via these feed services: CNN Newsource, NBC NewsChannel, ABC NewsOne, and Fox News Edge.
</item 31>

<item 32>
Better Call Saul (season 4)
The first and second seasons mainly took place in 2002, with season three advancing the storyline to 2003. The fourth season also takes place mainly in 2003,
with the last three episodes taking place in 2004. In season four, Jimmy (Bob Odenkirk) and Kim (Rhea Seehorn) struggle to cope with Chuck's (Michael McKean)
death. Howard Hamlin (Patrick Fabian) believes that his decision to force Chuck out of HHM led to Chuck's death, and suffers with depression and disengagement
from work. Mike (Jonathan Banks) performs security inspections at Madrigal, disregarding the fact that his consulting contract was supposed to be only a paper
transaction. Gus (Giancarlo Esposito) has his suspicions about Nacho (Michael Mando) after Hector's (Mark Margolis) stroke. Nacho becomes a mole for Gus inside
the Salamanca organization. Gus hires an engineer and construction crew to begin construction of the meth ``superlab ''under the industrial laundry. Lalo
Salamanca (Tony Dalton) arrives to begin running the family's drug business.
</item 32>

<item 33>
Lost (TV series)
Lost was filmed on Panavision 35 mm cameras almost entirely on the Hawaiian island of Oahu given the easily accessible, wide diversity of filming locations. The
original island scenes for the pilot were filmed at Mokulē'ia Beach, near the northwest tip of the island. Later beach scenes take place in secluded spots of
the famous North Shore. Cave scenes in the first season were filmed on a sound stage built at a Xerox parts warehouse, which had been empty since an employee
mass shooting took place there in 1999.  In 2006, the sound-stage and production offices moved to the Hawaii Film Office-operated Hawaii Film Studio, where the
sets depicting Season 2's "Swan Station" and Season 3's "Hydra Station" interiors were built.Various urban areas in and around Honolulu are used as stand-ins
for locations around the world, including California, New York, Iowa, Miami, South Korea, Iraq, Nigeria, United Kingdom, Paris, Thailand, Berlin, Maldives, and
Australia.
</item 33>

<item 34>
Thrill of a Lifetime
Thrill of a Lifetime is a television reality series (before that term was coined) created by Sidney M. Cohen (who also directed many of the episodes) and Willie
Stein. It was telecast from 1981 to 1988 in Canada on the CTV network. "Thrill of a Lifetime" gave viewers the chance to live their dreams, with thrills ranging
from daredevil adventures to the romantic. The program was hosted by Doug Paulson, with Teri Austin joining as co-host later in its run. One of the program's
more notable episodes was in its first season, when it arranged for an aspiring model named Shannon Tweed to pose for Playboy, which led to her becoming 1982's
Playmate of the Year and launching an acting career.
</item 34>

<item 35>
Dancing with the Stars (American season 24)
Episode Air date Rating / Share (18 -- 49) Viewers (millions) 18 -- 49 rank (Weekly) DVR 18 -- 49 DVR Viewers (millions) Total 18 -- 49 Total Viewers ``Week 1:
Premiere ''March 20, 2017 2.1 7 12.09 6 (tied) N / A 2.18 N / A 14.27`` Week 2'' March 27, 2017 1.7 6 11.12 11 (tied) N / A N / A N / A N / A ``Week 3: Vegas
Night ''April 3, 2017 1.5 5 10.47 13 (tied) N / A N / A N / A N / A`` Week 4: Most Memorable Year Night'' April 10, 2017 1.6 6 10.31 6 (tied) N / A 1.85 N / A
12.16 5 ``Week 5: Disney Night ''April 17, 2017 1.
</item 35>

<item 36>
Linwood Boomer
Linwood Boomer (born October 9, 1955) is a Canadian - American television producer, writer, and former actor. He is well known for playing the role of Adam
Kendall on the drama Little House on the Prairie, and for creating the Fox sitcom Malcolm in the Middle.
</item 36>

<item 37>
The Big Broadcast
The Big Broadcast is a 1932 American Pre-Code musical comedy film directed by Frank Tuttle and starring Bing Crosby, Stuart Erwin, and Leila Hyams. Based on the
play "Wild Waves" by William Ford Manley, the film is about a radio-singer who becomes a popular hit with audiences, but takes a casual approach to his career.
A casual affair leads to his dismissal, but his career is saved by the station manager who buys the station and gives him his job back. The film co-stars George
Burns and Gracie Allen in supporting roles. "The Big Broadcast" was produced by Paramount Pictures and was the first in a series of four "Big Broadcast" movies.
</item 37>

<item 38>
Ann Perkins
Ann Perkins Parks and Recreation character First appearance ``Pilot ''Last appearance`` Ann and Chris'' (regular) ``One Last Ride ''(guest appearance) Portrayed
by Rashida Jones Information Occupation Nurse Health Department Public Relations Director of Pawnee, Indiana Spouse (s) Chris Traeger Children Oliver Perkins -
Traeger Leslie Perkins - Traeger
</item 38>

<item 39>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 39>

<item 40>
Mara Marini
Mara Marini is a Canadian actress best known for her role as Brandi Maxxxx in the NBC comedy series Parks and Recreation. She has performed in several
independent films and plays in the Los Angeles theater scene, as well as making other television appearances.
</item 40>

<item 41>
The Big Arvo
The Big Arvo, originally titled The Big Breakfast, is an Australian television program that was broadcast on the Seven Network from 1999 until 2005. It began in
a morning timeslot under the name of "The Big Breakfast", before moving to the afternoon to make way for "AMV: All Music Video" and "Sunrise". The program was
presented by four hosts, who hosted the show in a large model bus. The program included segments such as "cool job" and "dare" to amuse younger viewers and to
teach viewers who had outgrown "Play School". It appeared in "K-Zone" magazine to celebrate 500 episodes.
</item 41>

<item 42>
Paul Leyden
Paul Augustine Leyden (born 16 December 1972) is an Australian actor, producer and screenwriter. He is best known for playing the role of Simon Frasier on the
daytime soap opera As the World Turns. He played Simon in the 2009 mini series ``Maneater ''. He also had a brief stint on The Young and the Restless as``
Blake''.
</item 42>

<item 43>
Amy Farrington
Amy Farrington (born September 20, 1966) is an American actress and model that is best known for her role as Stacey Devers on "The Michael Richards Show". She
was born in Boston, Massachusetts but raised in Garland, a suburb of Dallas, Texas. After attending a musical theatre conservatory program, she worked in local
and regional theatres before moving to Chicago. In Chicago, she performed at several theaters including The Bailwick Repertory, The Court Theatre and the
Steppenwolf Theatre. Twenty plays later, she moved to Los Angeles. Her first job was as a series regular in a pilot for NBC, followed by the series, "The
Michael Richards Show" (2000), for the same network. She then went on to star in pilots for several networks and guest-starred and recurred on numerous sitcoms
including "Will & Grace" (1998), "Just Shoot Me!" (1997), "Malcolm in the Middle" (2000), "Two and a Half Men" (2003), "The King of Queens" (1998) and "The New
Adventures of Old Christine" (2006). Young Sheldon (2018).
</item 43>

<item 44>
Log Lady
Margaret Lanterman (née Coulson), better known as the Log Lady, is a character in the television series Twin Peaks (1990 -- 1991), created by Mark Frost and
David Lynch. She is played by Catherine E. Coulson and appeared in both seasons of the show, the prequel film Twin Peaks: Fire Walk with Me, and the 2017
revival series.
</item 44>

<item 45>
Walker, Texas Ranger
Name Portrayed by Occupation Seasons Pilot 5 6 7 8 Cordell Walker Chuck Norris Texas Ranger Main James Trivette Clarence Gilyard Texas Ranger Main Alexandra
Cahill Sheree J. Wilson Assistant District Attorney Main CD Parker Gailard Sartain former Texas Ranger, bar owner Main Noble Willingham Main Raymond Firewalker
Floyd Westerman, Apesanahkwat Walker's uncle Main Guest Trent Malloy Jimmy Wlcek karate instructor, private detective Recurring Main Carlos Sandoval Marco
Sanchez police detective Recurring Main Francis Gage Judson Mills Texas Ranger Main Sydney Cooke Nia Peeples Texas Ranger Main
</item 45>

<item 46>
Shooter (TV series)
Shooter Promo art Genre Drama Action Thriller Based on Point of Impact by Stephen Hunter Developed by John Hlavin Starring Ryan Phillippe Shantel VanSanten
Cynthia Addai - Robinson Eddie McClintock Omar Epps Josh Stewart Gerald McRaney Composer (s) Bobby Krlic Country of origin United States Original language (s)
English No. of seasons No. of episodes 31 (list of episodes) Production Executive producer (s) Lorenzo di Bonaventura John Hlavin Stephen Levinson Mark Wahlberg
Producer (s) Ryan Phillippe Production location (s) Vancouver, British Columbia Santa Clarita, California Cinematography Michael Eley Jamie Reynoso Editor (s)
Gary D. Roach William Yeh Amy McGrath Zack Arnold Production company (s) Leverage Entertainment Closest to the Hole Productions Universal Cable Productions
Paramount Television Distributor NBCUniversal Television Distribution CBS Television Distribution Release Original network USA Network Original release November
15, 2016 (2016 - 11 - 15) -- September 13, 2018 (2018 - 09 - 13) External links Website
</item 46>

<item 47>
The Biggest Loser (season 1)
The Biggest Loser (season 1) is the first season of the NBC reality television series entitled "The Biggest Loser", which premiered on October 19, 2004. The
show features overweight contestants competing to lose the largest percentage of their body weight and receive the title of 'Biggest Loser,' along with a
$250,000 grand prize. The first season featured twelve contestants divided into two teams of six players. The teams were each led by a personal trainer, Bob
Harper with the Blue Team and Jillian Michaels with the Red Team. The first season was hosted by Caroline Rhea.
</item 47>

<item 48>
RuPaul's Drag Race (season 6)
RuPaul's Drag Race Season 6 Broadcast from February 24 (2014 - 02 - 24) -- May 19, 2014 (2014 - 05 - 19) Judges RuPaul Michelle Visage Santino Rice Host (s)
RuPaul Broadcaster Logo Competitors 14 Winner Bianca Del Rio Origin New York, NY Runner - up Adore Delano Courtney Act Chronology ◀ Season 6 ▶
</item 48>

<item 49>
List of Miami Dolphins broadcasters
Years Flagship station Play - by - play Color commentator Sideline reporter 1966 AM 610 WIOD Mel Allen Dan Bossler 1967 - 69 AM 610 WIOD Bob Gallagher Henry
Barrow 1970 AM 610 WIOD Joe Croghan Larry King Henry Barrow 1971 AM 610 WIOD Rick Weaver Larry King Henry Barrow 1972 AM 610 WIOD Rick Weaver Lou Creekmur Henry
Barrow 1973 AM 610 WIOD Rick Weaver Fred Woodson Henry Barrow 1974 - 76 AM 610 WIOD Rick Weaver Allan Minter 1977 - 91 AM 610 WIOD Rick Weaver Hank Goldberg
Henry Barrow 1992 - 93 AM 610 WIOD Rick Weaver Jim Mandich 1994 - 01 AM 610 WIOD Bill Zimpfer Jim Mandich 2002 - 04 AM 560 WQAM Howard David Jim Mandich 2005 -
06 AM 790 WAXY Jimmy Cefalo Joe Rose Nat Moore 2007 - 2009 AM 560 WQAM Jimmy Cefalo Jim Mandich and Joe Rose AM 940 WINZ / FM 105.
</item 49>

<item 50>
Highway to Heaven
Highway to Heaven is an American television drama series that ran on NBC from 1984 to 1989. The series aired for five seasons, running a total of 111 episodes.
The series starred Michael Landon as Jonathan Smith, and Victor French—-Landon's co-star from "Little House on the Prairie"-—as Mark Gordon. Jonathan is an
angel who has been stripped of his wings and is now "on probation", sent to Earth. He meets Mark, a retired policeman now bouncing from job to job. At first
distrustful of Jonathan, Mark comes to realize his true nature and is then given a job: to assist Jonathan in helping troubled people on Earth. Jonathan and
Mark are given assignments by "The Boss" (i.e. God), where they are required to use their humanity to help various troubled souls overcome their problems.
</item 50>

<item 51>
Love Around
"Love Around" was filmed entirely on location in Taiwan. Asia FM 92.7, the radio station depicted in the drama is an actual free to air radio station in Taiwan
with its headquarters and broadcasting station in Taoyuan City, Taoyuan County. The building and set used in the drama to depict the radio station is actually
an office building located at 257 Xinhu 2nd Rd., Neihu District, Taipei City, which is only a few blocks from Sanlih's broadcasting headquarters in the Neihu
District of Taipei. The resort that Zhou Zhen owns is the former "Leo Ocean Resort" now called "EHR Hotels & Resorts Yilan", located in Yilan County. The homes
of both main lead characters are located in the newly developed area of Danshui District New Taipei City.
</item 51>

<item 52>
Big Little Lies (TV series)
Reese Witherspoon as Madeline Martha Mackenzie Nicole Kidman as Celeste Wright Shailene Woodley as Jane Chapman Alexander Skarsgård as Perry Wright, Celeste's
husband Adam Scott as Ed Mackenzie, Madeline's husband Zoë Kravitz as Bonnie Carlson, Nathan's second wife James Tupper as Nathan Carlson, Madeline's ex-husband
Jeffrey Nordling as Gordon Klein, Renata's husband Laura Dern as Renata Klein Kathryn Newton as Abigail Carlson (season 2, recurring season 1), Madeline's elder
daughter Sarah Sokolovic as Tori Bachman (season 2, recurring season 1) Meryl Streep as Mary Louise Wright (season 2), Perry's mother Crystal Fox as Elizabeth
Howard (season 2)
</item 52>

<item 53>
KINT-FM
KINT-FM (93.9 FM) is licensed to serve El Paso, Texas. The station is currently owned by Entravision Communications. The station is airing a format called "La
Suavecita", licensed to El Paso. Its studio facilities are located on North Mesa Street/Highway 20 in northwest El Paso, and its transmitter is located atop the
Franklin Mountains in the El Paso city limits.
</item 53>

<item 54>
The Big Story (radio and TV series)
The Big Story is an American radio and television crime drama which dramatized the true stories of real-life newspaper reporters. The only continuing character
was the narrator, Bob Sloane.
</item 54>

<item 55>
Fox Sports West and Prime Ticket
Fox Sports West and Prime Ticket are American regional sports networks owned by The Walt Disney Company, and operate as Fox Sports Networks affiliates. The
channels broadcast regional coverage of professional and collegiate sports events in California, focusing primarily on professional sports teams based in the
Greater Los Angeles area. Fox Sports West and Prime Ticket maintain general offices and studios based at the Staples Center in Downtown Los Angeles.
</item 55>

<item 56>
Chris Harrison
Christopher Bryan Harrison (born July 26, 1971) is an American television and game show host, best known for his role as host of the ABC reality television
dating show, The Bachelor since 2002, and its spin - offs The Bachelorette since 2003, Bachelor Pad from 2010 to 2012, Bachelor in Paradise since 2014, the
first season of Bachelor in Paradise: After Paradise in 2015, Bachelor Live in 2016, and The Bachelor Winter Games in 2018. He has also served as the host of
the syndicated version of Who Wants to Be a Millionaire? since 2015.
</item 56>

<item 57>
Eric Forrester
Eric Forrester is a fictional character from the American CBS Daytime soap opera "The Bold and the Beautiful", played by John McCook. He made his debut screen
appearance on March 23, 1987, the show's first episode. The character appeared briefly on "The Young and the Restless" in 1993, 1995, 1996, 2005, 2008, 2013,
and 2017. McCook had also played Lance Prentiss from 1976 to 1980.
</item 57>

<item 58>
The Biggest Loser (season 2)
The Biggest Loser (season 2) is the second season of the NBC competitive reality television series entitled "The Biggest Loser". The second season premiered on
September 13, 2005, and like season one features overweight contestants who compete by trying to lose the most weight. The show is hosted by comedian Caroline
Rhea, with Bob Harper and Jillian Michaels joining as the
</item 58>

<item 59>
WRMN
WRMN (1410 AM) is an American radio station licensed to serve the community of Elgin, Illinois. The station's broadcast license is held by Elgin Community
Broadcasting LLC.
</item 59>

<item 60>
The Challenge (TV series)
Later on, however, the series began using hosts: Eric Nies and Mark Long co-hosted a season, and Jonny Moseley and Dave Mirra hosted various seasons before T.J.
Lavin became the show's regular host by the 11th season.
</item 60>

<item 61>
The Challenge (TV series)
The Challenge (originally known as Road Rules: All Stars, followed by Real World / Road Rules Challenge) is a reality game show on MTV that is spun off from the
network's two reality shows, Real World and Road Rules. It features alumni from these two shows, in addition to first - time cast members called 'Fresh Meat',
alumni from Are You the One?, and relatives of these cast members called 'Bloodlines', competing against one another for a cash prize. The Challenge is
currently hosted by T.J. Lavin. The series premiered on June 1, 1998. The title of the show was originally Road Rules: All Stars before it was renamed Real
World / Road Rules Challenge by the show's 2nd season, then later abridged to simply The Challenge by the show's 19th season. The series initially used no hosts
but instead a former cast member who had been kicked off his or her season, providing assignments as ``Mr. ''or`` Ms. Big'' (David ``Puck ''Rainey, David
Edwards, and Gladys Sanabria served this role).
</item 61>

<item 62>
Rick Leventhal
Richard Gary Leventhal (born January 24, 1960), known professionally as Rick Leventhal, is an American reporter. He has been a senior correspondent for Fox News
Channel based in New York City since June 1997. Before joining Fox, he spent 10 years in local news, reporting and anchoring in markets including Columbia,
South Carolina; Spartanburg, South Carolina; West Palm Beach, Florida; Miami; Chicago; and New York City. He is a graduate of American University in Washington,
D.C., with a B.A. in broadcast journalism.
</item 62>

<item 63>
Hell's Kitchen (American season 2)
Season 2 of Hell's Kitchen was cast during November 2005, started on June 12, 2006 and concluded on August 14, 2006. The winner was Heather West. Her prize was
the position of executive chef at the Red Rock Resort Spa and Casino in Las Vegas with a salary of $250,000, where she worked as chef at the Terra Rossa
Restaurant.
</item 63>

<item 64>
Pam Beesly
While he is asked how he`` would function here in New York'', Jim is shown to have his mind back in Scranton, still distracted by the thought of Pam. Jim
withdraws his name from consideration and drives back to the office, where he interrupts a talking head Pam is doing for the documentary crew by asking her out
for dinner. She happily accepts, visibly moved, abandoning a train of thought about how she would be fine if Jim got the job and never came back to Scranton.
Karen quits soon after, becoming the regional manager at Dunder Mifflin's Utica branch.
</item 64>

<item 65>
KKVU
KKVU (104.5 FM, "U 104.5") is a commercial radio station licensed to Stevensville, Montana, serving the Missoula, Montana area, owned by Simmons Media Ventures,
LLC, through licensee Missoula Broadcasting Company, LLC. KKVU airs an Adult Top 40 music format.
</item 65>

<item 66>
Cristina Yang
Oh originally auditioned for the role of Miranda Bailey, although Chandra Wilson was ultimately cast in the part. Oh has received generally positive reviews for
her portrayal, with Mark Perigard of the Boston Herald considering her friendship with Meredith to be ``the secret core of Grey's ''. Oh has also garnered
numerous awards and nominations for her role as Yang, including Golden Globe and Screen Actors Guild Award wins in 2006. She was additionally nominated for the
Primetime Emmy Award for Outstanding Supporting Actress in a Drama Series each year, from 2005 to 2009. Characterizing the character, ABC noted her
competitiveness, ambition, and intelligence as her main traits, while her aggressive, and tactless attitude was highlighted as her main weakness. In May 2012,
E! Online reported that Oh had signed on for two more years, along with her fellow cast members. Oh left the show after season 10, and her character Cristina
Yang was written out of the storyline as a main cast member.
</item 66>

<item 67>
Calle 7 (season 2)
The second season of Calle 7 began on Monday, August 3 of 2009. The new competitors were presented, and called "Challenging Team", they will team up to compete
against the well known "Team Calle 7" that includes the first season winner Francisco "Chapu" Puelles. The competition system is the same as the one utilized in
the first season; On Mondays and Wednesdays, the two teams compete in three events, each worth 100, 200 and 300 points. The winner of those days is saved from
competing in elimination, while the loser has to compete among themselves on Tuesdays and Thursdays to elect a nominated team member. The elimination
competition is on Fridays, and the loser leaves Calle 7 for ever. This season is formally presented Jean Philippe Cretton as the co-host of Calle 7.
</item 67>

<item 68>
I Love Money
I Love Money is an American reality television series airing on VH1 and produced by 51 Minds Entertainment, a subsidiary of Endemol, and is a spin-off of
"Flavor of Love", "Charm School", "I Love New York", "Rock of Love", "Real Chance of Love", "For the Love of Ray J", "Daisy of Love" and "Megan Wants a
Millionaire". Former contestants on these shows compete in physical and mental challenges, aiming for a $250,000 grand prize. Created by executive producers
Cris Abrego and Mark Cronin.
</item 68>

<item 69>
The Million Dollar Drop
The Million Dollar Drop is a game show which airs on Nine Network in Australia and is based on the UK series "The Million Pound Drop Live". However, unlike the
original UK version, it is not broadcast live, and there are several changes to the format. The show premiered on 21 March 2011 and is hosted by Eddie McGuire.
</item 69>

<item 70>
Linwood Boomer
Linwood Boomer (born October 9, 1955) is a Canadian - American television producer, writer, and former actor. He is known for playing the role of Adam Kendall
on the drama Little House on the Prairie, and for creating the Fox sitcom Malcolm in the Middle.
</item 70>

<item 71>
Whose Line Is It Anyway? (American TV series)
Whose Line Is It Anyway? Genre Comedy Created by Dan Patterson Mark Leveson Presented by Drew Carey Aisha Tyler Starring Ryan Stiles Colin Mochrie Wayne Brady
Country of origin United States Original language (s) English No. of seasons 14 No. of episodes 314 (list of episodes) Production Running time 22 minutes
Production company (s) Hat Trick Productions Warner Bros. Television Angst Productions Warner Horizon Television Release Original network ABC (1998 -- 2004) ABC
Family (2005 -- 2007) The CW (2013 --) Picture format 4: 3 (ABC) HDTV 1080i (The CW) Original release August 5, 1998 (1998 - 08 - 05) -- present Chronology
Related shows Whose Line Is It Anyway? (UK TV series) External links Website
</item 71>

<item 72>
KXVO
KXVO signed on the air on June 10, 1995 as an affiliate of The WB, which debuted nationally almost five months earlier on January 11 of that year; the station
was originally owned by Cocola Broadcasting, but was operated by Pappas Telecasting under a local marketing agreement. In the interim six months, Omaha did have
access to the WB via cable and satellite providers through Chicago-based national superstation WGN. Cocola would later sell the station to Mitts Telecasting
Company in 2000, which retained the LMA with Pappas.
</item 72>

<item 73>
American Idol
A special tribute to Simon Cowell was presented in the finale for his final season with the show. Many figures from the show's past, including Paula Abdul, made
an appearance.
</item 73>

<item 74>
Better Living TV Theater
Better Living TV Theater was an early American television program originally broadcast on ABC and later on the now defunct DuMont Television Network. The
documentary series, featuring moderator Fischer Black, ran from 1953 to 1954. The ABC version was a summer replacement series which aired on Sunday afternoons.
The final ABC broadcast occurred on August 16, 1953.
</item 74>

<item 75>
WIOD
WIOD (610 AM) is a talk radio-formatted radio station in Miami, Florida, owned by iHeartMedia. Its studios are located at the iHeart Broadcasting Complex in
Miramar and the transmitter site is in North Bay Village next to studios and offices of FOX Television affiliate WSVN. Most of WIOD's weekday schedule is made
up of nationally syndicated talk programs, including Rush Limbaugh, Sean Hannity, Glenn Beck and George Noory. A weekday morning news-talk program is hosted by
Jimmy Cefalo.
</item 75>

<item 76>
Pam Beesly
Pam participates in an art show, but few people attend. Her co-worker, Oscar, brings his partner along who, not knowing that Pam is standing behind him,
criticizes her work by proclaiming that ``real art requires courage. ''Oscar then goes on to say that courage is n't one of Pam's strong points. Affected by
this statement, Pam tells the documentary crew that she is going to be more honest, culminating in a dramatic coal walk during the next - to - last episode of
the season,`` Beach Games'', and a seemingly sincere speech to Jim in front of the entire office about their relationship. Michael also comes to the art show
and reveals his erratically kind heart and loyalty by buying, framing and hanging Pam's drawing of the Dunder Mifflin building in the office. In the season
finale, ``The Job, ''she leaves a friendly note in Jim's briefcase and an old memento depicting the 'gold medal' yogurt lid from the Office Olympics, which he
sees during an interview for a job at Corporate in New York City.
</item 76>

<item 77>
Celebrity Big Brother (American TV series)
The main television coverage of Celebrity Big Brother was screened on CBS during the winter of the 2017 -- 18 network television season. CBS decided to schedule
the spin - off during the February 2018 sweeps period to counterprogram NBC's coverage of the 2018 Winter Olympics. Episodes aired on Sundays, Mondays,
Wednesdays, and Fridays with two special episodes on Thursday, February 8 and Saturday, February 24. All episodes aired for one hour and aired from 8: 00 - 9:
00 p.m. EST; the Friday episodes and the season finale, however, ran for two hours each (from 8: 00 - 10: 00 p.m. EST). The live Internet feeds returned for the
American version of Celebrity Big Brother as part of CBS All Access. Alongside the weekly shows on CBS, the companion series Big Brother: After Dark returned on
Pop under the title Celebrity Big Brother: After Dark. The show provided live coverage nightly from inside the House.
</item 77>

<item 78>
Josh Flagg
He is an original cast member on the show "Million Dollar Listing Los Angeles" on the Bravo television network. The show follows young real estate agents in Los
Angeles as they sell high-end homes. Flagg has been recognized by "The Wall Street Journal" as one of the top-ranked agents in California and nationally by
sales volume and as a top 25 real estate agent by "The Hollywood Reporter".
</item 78>

<item 79>
Pam Belluck
Pam Belluck, an American journalist and author, is a health and science writer for "The New York Times" and author of the acclaimed nonfiction book "Island
Practice," which is in development for a television series.
</item 79>

<item 80>
Tim Credeur
Timothy Wallace Credeur II (born July 9, 1977) is a retired American mixed martial artist. He was a cast member of SpikeTV's "The Ultimate Fighter 7" and was
defeated by fellow cast member Jesse Taylor in the semi-finals. He was then brought back into the competition following the disqualification of Taylor. He
fought C.B. Dollaway for a spot in the finals and lost to Dollaway via decision.
</item 80>

<item 81>
The Biggest Loser Brunei: Lose It All
The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei, which is the Bruneian version of the NBC reality television
series The Biggest Loser. This season called Lose It All because this is the biggest show of this Brunei's series and to prove to people for keep losing weight
weather on the ranch or outside the ranch. This season premiered March 13, 2012. This season introduce the new trainer, Cristine Phoebe for replacing Juliana
Mikael which not return for her third season.
</item 81>

<item 82>
The Biggest Loser (season 16)
The Biggest Loser: Glory Days is the sixteenth season of The Biggest Loser which premiered on September 11, 2014 on NBC. Bob Harper and Dolvett Quince returned
as trainers, while Jillian Michaels decided to leave the show. There are two new trainers this season: Jessie Pavelka and Jennifer Widerstrom. This season, the
contestants are all former athletes including former National Football League players and Olympic Gold medalists. The contestants competed to win a $250,000
prize which was awarded to Toma Dobrosavljevic, the contestant with the highest percentage of weight loss.
</item 82>

<item 83>
Alan Roach
Alan Roach is an American sports announcer and radio personality. He currently is the public address announcer for the Minnesota Vikings, Colorado Avalanche,
and Colorado Rapids. Roach is also the voice of NFL events worldwide, and a public address announcer at 5 Olympic Games. He was the voice of the underground
train system in Denver International Airport. His announcing credits include 8 Super Bowls, 5 Olympic gold medal hockey games, and multiple All-Star games for
the National Football League, National Hockey League, and Major League Baseball.
</item 83>

<item 84>
WRLS-FM
WRLS-FM (92.3 FM) is a radio station licensed to serve the community of Hayward, Wisconsin, United States. The station's broadcast license is held by
Vacationland Broadcasting, Inc.
</item 84>

<item 85>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 85>

<item 86>
This Is Your Life
This Is Your Life was an American reality documentary series broadcast on NBC radio from 1948 to 1952, and on NBC television from 1952 to 1961. It was
originally hosted by its creator and producer Ralph Edwards. In the program, the host would surprise guests and then take them through a retrospective of their
lives in front of an audience, including appearances by colleagues, friends, and family. Edwards revived the show in 1971 -- 1972, and Joseph Campanella hosted
a version in 1983. Edwards returned for some specials in the late 1980s, before his death in 2005.
</item 86>

<item 87>
Randi Mayem Singer
Randi Mayem Singer earned her undergraduate degree in political science at the University of California, Berkeley, before pursuing a career in broadcast
journalism. Before selling her first script, Singer worked as a news reporter for KMEL San Francisco and as a news anchor for LA radio stations KRLA, KRTH and
KFI, using the pseudonym Randi Allison.
</item 87>

<item 88>
Beto Rockfeller
"Beto Rockfeller" is often mentioned as a turning point for the telenovela format in Brazil. It abandoned the melodramatic, artificial tone of previous shows
for a more naturalistic approach, with the presence of a morally ambiguous protagonist and the use of colloquial language; characters would often mention actual
news and gossips of the time. It also was the first telenovela to use contemporary pop hit songs in its soundtrack, rather than purely orchestral music.
</item 88>

<item 89>
KYSE
KYSE is a Regional Mexican radio station at 94.7 FM in El Paso, Texas, airing the "La Tricolor " format from its owner, Entravision Communications. The station
has been an Alternative Rock station KHRO (Hero 94.7) and Country stations KATM and KSET. Its studio facilities are located on North Mesa Street/Highway 20 in
northwest El Paso, and its transmitter is located atop the Franklin Mountains in the El Paso city limits.
</item 89>

<item 90>
Scariest Places on Earth
Scariest Places on Earth is an American paranormal reality television series that originally aired from October 23, 2000, to October 29, 2006, on Fox Family,
and later ABC Family. The show was hosted by Linda Blair, with narration by Zelda Rubinstein. The show featured reported cases of the paranormal by detailing
the location's history, and then sending an ordinary family to visit the location in a reality TV-style vigil.
</item 90>

<item 91>
KABG
KABG (98.5 MHz) is an American radio station licensed to Los Alamos, New Mexico serving the Santa Fe and Albuquerque radio markets. It is owned by American
General Media and has a classic hits format playing top 40 hits mostly from the 1970s to the early 1990s. Its studios are located in Northeast Albuquerque and
the transmitter tower is located west of Los Alamos, New Mexico.
</item 91>

<item 92>
Money Monster
Flamboyant television financial expert Lee Gates is in the midst of the latest edition of his show, Money Monster. Less than 24 hours earlier, IBIS Clear
Capital's stock inexplicably cratered, apparently due to a glitch in a trading algorithm, costing investors $800 million. Lee planned to have IBIS CEO Walt
Camby appear for an interview about the crash, but Camby unexpectedly left for a business trip to Geneva.
</item 92>

<item 93>
Ex on the Beach (American TV series)
Ex on the Beach Genre Reality game show Presented by Romeo Miller Country of origin United States Original language (s) English No. of seasons No. of episodes
10 Production Location (s) Hilo, Hawaii Release Original network MTV Original release April 19, 2018 (2018 - 04 - 19) -- present Chronology Related shows Are
You the One? The Bachelor The Bachelorette Bad Girls Club Big Brother The Challenge Vanderpump Rules External links Website
</item 93>

<item 94>
MacGruder and Loud
This was one of the few failures from Aaron Spelling's production company in its history, since it was picked by ABC to debut right after the Super Bowl in 1985
and was heavily promoted during the game. The promotion resulted in high ratings at first, but the series was cancelled three months into its run, after ranking
40th out of 104 programs that aired that season with an average 15.76 household rating, according to TVTango.com. The ratings decline was blamed on ABC's
repeated changing of the show's timeslot before settling on Monday nights at 10:00 p.m., known as "the graveyard slot."
</item 94>

<item 95>
La Ferme Célébrités
La Ferme Célébrités is the French version of the international TV show "The Farm", produced in France by Endemol and broadcast on TF1. A certain number of
B-List celebrities (about 14) appear on it. The show was running in 2004 and 2005, then in 2010. It was hosted by Christophe Dechavanne and Patrice Carmouze in
2004 and 2005 . The farm was located in Visan, Vaucluse in the first seasons. For the season 3, the farm is located in South Africa, Benjamin Castaldi (who
hosted the French Pop Idol and the French Big Brother, "Secret Story") and Jean-Pierre Foucault (Miss France and Who wants to be a millionaire?) are the new
hosts.
</item 95>

<item 96>
Taxi Orange
Taxi Orange was an alternative to the "Big Brother" reality show, quite popular in Austria. It was broadcast by the public television channel ORF. The idea,
like "Big Brother", was to lock up a group of people in a closed environment, only allowed to leave in an orange taxi, so they were still able to interact with
the world outside.
</item 96>

<item 97>
KRQQ
KRQQ is an FM radio station in Tucson, Arizona, which is licensed to broadcast on the frequency of 93.7 MHz. It has a power of 93,000 watts effective radiated
power and is owned by . Its transmitter is on Tucson Mountain. Known as 93.7 KRQ, the station plays Top 40 (CHR) music, and its primary audience or demographic
is teens and young adults. Its studios are located north of downtown Tucson along Oracle Road.
</item 97>

<item 98>
KVCK (AM)
KVCK (1450 AM) is a radio station broadcasting a classic hits format to the Wolf Point, Montana, United States, area. The station is owned by WolfTrax
Broadcasting, LLC, and features programming from ABC Radio.
</item 98>

<item 99>
The Race Race
The Race Race was a 2008 radio show on Australia-wide radio station Triple J by Australian comedian team The Chaser. It was hosted by Chaser members Craig
Reucassel and Chris Taylor, with guest appearances from fellow Chaser member Chas Licciardello. The show directly commented on the 2008 United States
presidential election.
</item 99>

<item 100>
Who Wants to Be a Millionaire (American game show)
The original U.S. version aired on ABC from August 16, 1999 to June 27, 2002, and was hosted by Regis Philbin. The daily syndicated version of the show began
airing on September 16, 2002, and was hosted for eleven seasons by Meredith Vieira until May 31, 2013. Later hosts included Cedric the Entertainer in the 2013
-- 14 season, Terry Crews in the following season (2014 -- 15), and Chris Harrison, who began hosting on September 14, 2015.
</item 100>
=== END ITEM id=04a3ff252767f200 ===
