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

=== ITEM id=000a543178f6f95f ===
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
Jesse Stone: Lost in Paradise
Tom Selleck as Jesse Stone Mackenzie Foy as Jenny Luke Perry as Richard, the ``Boston Ripper ''Leslie Hope as Lt. Sydney Greenstreet William Devane as Dr. Dix
William Sadler as Gino Fish Amelia Rose Blaire as Charlotte / Amelia Hope Gloria Reuben as Thelma Gleffey Al Sapienza as Bruce Davies Tara Yelland as Mavis
Davies Alex Carter as Detective Dan Leary Christine Tizzard as Amanda Kohl Sudduth as Luther`` Suitcase'' Simpson Kerri Smith as Sister Mary John Ned the Dog as
Steve
</item 1>

<item 2>
The Big Story (radio and TV series)
The Big Story is an American radio and television crime drama which dramatized the true stories of real-life newspaper reporters. The only continuing character
was the narrator, Bob Sloane.
</item 2>

<item 3>
The Biggest Loser (season 5)
The Biggest Loser: Couples is the fifth season of the NBC reality television series "The Biggest Loser". The fifth season premiered on January 1, 2008 with ten
overweight couples competing for a cash prize of $250,000. This season featured Alison Sweeney as the host, with trainers Bob Harper and Jillian Michaels; all
three returning from season four.
</item 3>

<item 4>
Ali Vincent
Alison "Ali" Vincent is the winner of the of the fitness reality television show "The Biggest Loser", which aired in early 2008. Vincent's in-competition weight
loss of 112 pounds earned her a $250,000 prize, and the first win by a female of a United States "The Biggest Loser" season. Vincent is to be featured as a
spokeswoman in print and television advertisements for fitness center chain 24 Hour Fitness, Biggest Loser ProteinG manufactured by Designer Whey and Infinity
Insurance.
</item 4>

<item 5>
Paul Leyden
Paul Augustine Leyden (born 16 December 1972) is an Australian actor, producer and screenwriter. He is best known for playing the role of Simon Frasier on the
daytime soap opera As the World Turns. He played Simon in the 2009 mini series ``Maneater ''. He also had a brief stint on The Young and the Restless as``
Blake''.
</item 5>

<item 6>
Miles Straume
Miles Straume is a fictional character played by Ken Leung on the ABC television series "Lost". Miles is introduced early in the fourth season as a hotheaded
and sarcastic medium as a crew member aboard the freighter called the "Kahana" that is offshore the island where most of "Lost" takes place. Miles arrives on
the island and is eventually taken captive by John Locke (played by Terry O'Quinn), who suspects that those on the freighter are there to harm his fellow crash
survivors of Oceanic Airlines Flight 815 and expose the island to the general public. Miles is on a mission to obtain Ben Linus (Michael Emerson); instead, he
tries to cut a deal with Ben to lie to Miles's employer Charles Widmore (Alan Dale) that Ben is dead.
</item 6>

<item 7>
Linwood Boomer
Linwood Boomer (born October 9, 1955) is a Canadian - American television producer, writer, and former actor. He is well known for playing the role of Adam
Kendall on the drama Little House on the Prairie, and for creating the Fox sitcom Malcolm in the Middle.
</item 7>

<item 8>
Chris Harrison
Christopher Bryan Harrison (born July 26, 1971) is an American television and game show host, best known for his role as host of the ABC reality television
dating show, The Bachelor since 2002, and its spin - offs The Bachelorette since 2003, Bachelor Pad from 2010 to 2012, Bachelor in Paradise since 2014, the
first season of Bachelor in Paradise: After Paradise in 2015, Bachelor Live in 2016, and The Bachelor Winter Games in 2018. He has also served as the host of
the syndicated version of Who Wants to Be a Millionaire? since 2015.
</item 8>

<item 9>
The Biggest Loser (season 1)
The Biggest Loser (season 1) is the first season of the NBC reality television series entitled "The Biggest Loser", which premiered on October 19, 2004. The
show features overweight contestants competing to lose the largest percentage of their body weight and receive the title of 'Biggest Loser,' along with a
$250,000 grand prize. The first season featured twelve contestants divided into two teams of six players. The teams were each led by a personal trainer, Bob
Harper with the Blue Team and Jillian Michaels with the Red Team. The first season was hosted by Caroline Rhea.
</item 9>

<item 10>
This Is Your Life
This Is Your Life was an American reality documentary series broadcast on NBC radio from 1948 to 1952, and on NBC television from 1952 to 1961. It was
originally hosted by its creator and producer Ralph Edwards. In the program, the host would surprise guests and then take them through a retrospective of their
lives in front of an audience, including appearances by colleagues, friends, and family. Edwards revived the show in 1971 -- 1972, and Joseph Campanella hosted
a version in 1983. Edwards returned for some specials in the late 1980s, before his death in 2005.
</item 10>

<item 11>
The Biggest Loser (season 16)
The Biggest Loser: Glory Days is the sixteenth season of The Biggest Loser which premiered on September 11, 2014 on NBC. Bob Harper and Dolvett Quince returned
as trainers, while Jillian Michaels decided to leave the show. There are two new trainers this season: Jessie Pavelka and Jennifer Widerstrom. This season, the
contestants are all former athletes including former National Football League players and Olympic Gold medalists. The contestants competed to win a $250,000
prize which was awarded to Toma Dobrosavljevic, the contestant with the highest percentage of weight loss.
</item 11>

<item 12>
Murphy Brown
In the show's 1991 -- 92 season, Murphy became pregnant. When her baby's father (ex-husband and current underground radical Jake Lowenstein) expressed his
unwillingness to give up his own lifestyle to be a parent, Murphy chose to have the child and raise it alone. Another major fiction - reality blending came at
Murphy's baby shower: the invited guests were journalists Katie Couric, Joan Lunden, Paula Zahn, Mary Alice Williams and Faith Daniels, who treated the
fictional Murphy and Corky as friends and peers.
</item 12>

<item 13>
Randi Mayem Singer
Randi Mayem Singer earned her undergraduate degree in political science at the University of California, Berkeley, before pursuing a career in broadcast
journalism. Before selling her first script, Singer worked as a news reporter for KMEL San Francisco and as a news anchor for LA radio stations KRLA, KRTH and
KFI, using the pseudonym Randi Allison.
</item 13>

<item 14>
Winners & Losers
Winners & Losers is an Australian television drama series first broadcast on the Seven Network on 22 March 2011. It was created by the producers of "Packed to
the Rafters" and is aired in the show's former time slot. "Winners & Losers" focuses on the lives of four women living in Melbourne, after they win a large
amount of money in the Oz Lotto. Seven renewed "Winners & Losers" for a second season in July 2011 and it began airing from 26 June 2012. Two months later, it
was announced the series had been renewed for a third season. A fourth season was confirmed on 19 December 2013. A fifth season was confirmed on 3 December
2014.
</item 14>

<item 15>
The Big Broadcast
The Big Broadcast is a 1932 American Pre-Code musical comedy film directed by Frank Tuttle and starring Bing Crosby, Stuart Erwin, and Leila Hyams. Based on the
play "Wild Waves" by William Ford Manley, the film is about a radio-singer who becomes a popular hit with audiences, but takes a casual approach to his career.
A casual affair leads to his dismissal, but his career is saved by the station manager who buys the station and gives him his job back. The film co-stars George
Burns and Gracie Allen in supporting roles. "The Big Broadcast" was produced by Paramount Pictures and was the first in a series of four "Big Broadcast" movies.
</item 15>

<item 16>
Ex on the Beach (American TV series)
Ex on the Beach Genre Reality game show Presented by Romeo Miller Country of origin United States Original language (s) English No. of seasons No. of episodes
10 Production Location (s) Hilo, Hawaii Release Original network MTV Original release April 19, 2018 (2018 - 04 - 19) -- present Chronology Related shows Are
You the One? The Bachelor The Bachelorette Bad Girls Club Big Brother The Challenge Vanderpump Rules External links Website
</item 16>

<item 17>
Josh Flagg
He is an original cast member on the show "Million Dollar Listing Los Angeles" on the Bravo television network. The show follows young real estate agents in Los
Angeles as they sell high-end homes. Flagg has been recognized by "The Wall Street Journal" as one of the top-ranked agents in California and nationally by
sales volume and as a top 25 real estate agent by "The Hollywood Reporter".
</item 17>

<item 18>
The Biggest Loser Brunei: Lose It All
The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei, which is the Bruneian version of the NBC reality television
series The Biggest Loser. This season called Lose It All because this is the biggest show of this Brunei's series and to prove to people for keep losing weight
weather on the ranch or outside the ranch. This season premiered March 13, 2012. This season introduce the new trainer, Cristine Phoebe for replacing Juliana
Mikael which not return for her third season.
</item 18>

<item 19>
Amy Farrington
Amy Farrington (born September 20, 1966) is an American actress and model that is best known for her role as Stacey Devers on "The Michael Richards Show". She
was born in Boston, Massachusetts but raised in Garland, a suburb of Dallas, Texas. After attending a musical theatre conservatory program, she worked in local
and regional theatres before moving to Chicago. In Chicago, she performed at several theaters including The Bailwick Repertory, The Court Theatre and the
Steppenwolf Theatre. Twenty plays later, she moved to Los Angeles. Her first job was as a series regular in a pilot for NBC, followed by the series, "The
Michael Richards Show" (2000), for the same network. She then went on to star in pilots for several networks and guest-starred and recurred on numerous sitcoms
including "Will & Grace" (1998), "Just Shoot Me!" (1997), "Malcolm in the Middle" (2000), "Two and a Half Men" (2003), "The King of Queens" (1998) and "The New
Adventures of Old Christine" (2006). Young Sheldon (2018).
</item 19>

<item 20>
Thrill of a Lifetime
Thrill of a Lifetime is a television reality series (before that term was coined) created by Sidney M. Cohen (who also directed many of the episodes) and Willie
Stein. It was telecast from 1981 to 1988 in Canada on the CTV network. "Thrill of a Lifetime" gave viewers the chance to live their dreams, with thrills ranging
from daredevil adventures to the romantic. The program was hosted by Doug Paulson, with Teri Austin joining as co-host later in its run. One of the program's
more notable episodes was in its first season, when it arranged for an aspiring model named Shannon Tweed to pose for Playboy, which led to her becoming 1982's
Playmate of the Year and launching an acting career.
</item 20>

<item 21>
The Race Race
The Race Race was a 2008 radio show on Australia-wide radio station Triple J by Australian comedian team The Chaser. It was hosted by Chaser members Craig
Reucassel and Chris Taylor, with guest appearances from fellow Chaser member Chas Licciardello. The show directly commented on the 2008 United States
presidential election.
</item 21>

<item 22>
The Challenge (TV series)
The Challenge (originally known as Road Rules: All Stars, followed by Real World / Road Rules Challenge) is a reality game show on MTV that is spun off from the
network's two reality shows, Real World and Road Rules. It features alumni from these two shows, in addition to first - time cast members called 'Fresh Meat',
alumni from Are You the One?, and relatives of these cast members called 'Bloodlines', competing against one another for a cash prize. The Challenge is
currently hosted by T.J. Lavin. The series premiered on June 1, 1998. The title of the show was originally Road Rules: All Stars before it was renamed Real
World / Road Rules Challenge by the show's 2nd season, then later abridged to simply The Challenge by the show's 19th season. The series initially used no hosts
but instead a former cast member who had been kicked off his or her season, providing assignments as ``Mr. ''or`` Ms. Big'' (David ``Puck ''Rainey, David
Edwards, and Gladys Sanabria served this role).
</item 22>

<item 23>
American Idol
A special tribute to Simon Cowell was presented in the finale for his final season with the show. Many figures from the show's past, including Paula Abdul, made
an appearance.
</item 23>

<item 24>
WLUJ
WLUJ is a Christian radio station licensed to Springfield, Illinois, broadcasting on 89.7 MHz FM. The station is owned by Cornerstone Community Radio.
</item 24>

<item 25>
KFRU
KFRU (1400 AM) is a radio station located in Columbia, Missouri, broadcasting with 1 kW of power. Its programming format consists primarily of news, talk and
sports. The station is licensed to Cumulus Media.
</item 25>

<item 26>
Lost (TV series)
For example, scenes set in a Sydney Airport were filmed at the Hawaii Convention Center, while a World War II-era bunker was used as both an Iraqi Republican
Guard installation and a Dharma Initiative research station. Scenes set in Germany during the winter were filmed at the Bernice P. Bishop Museum, with crushed
ice scattered everywhere to create snow and Russian storeshop and automobile signs on the street. Several scenes in the Season 3 finale, "Through the Looking
Glass", were shot in Los Angeles, including a hospital set borrowed from Grey's Anatomy. Two scenes during season four were filmed in London because Alan Dale,
who portrays Widmore, was at the time performing in the musical Spamalot and was unable to travel to Hawaii. Extensive archives of filming locations are tracked
at a repository at the Lost Virtual Tour.
</item 26>

<item 27>
Tammy Leitner
Tamara Leitner (born July 3, 1972 in San Diego, California) is an investigative TV reporter and former reality television contestant.
</item 27>

<item 28>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 28>

<item 29>
La Ferme Célébrités
La Ferme Célébrités is the French version of the international TV show "The Farm", produced in France by Endemol and broadcast on TF1. A certain number of
B-List celebrities (about 14) appear on it. The show was running in 2004 and 2005, then in 2010. It was hosted by Christophe Dechavanne and Patrice Carmouze in
2004 and 2005 . The farm was located in Visan, Vaucluse in the first seasons. For the season 3, the farm is located in South Africa, Benjamin Castaldi (who
hosted the French Pop Idol and the French Big Brother, "Secret Story") and Jean-Pierre Foucault (Miss France and Who wants to be a millionaire?) are the new
hosts.
</item 29>

<item 30>
Better Living TV Theater
Better Living TV Theater was an early American television program originally broadcast on ABC and later on the now defunct DuMont Television Network. The
documentary series, featuring moderator Fischer Black, ran from 1953 to 1954. The ABC version was a summer replacement series which aired on Sunday afternoons.
The final ABC broadcast occurred on August 16, 1953.
</item 30>

<item 31>
The Big Arvo
The Big Arvo, originally titled The Big Breakfast, is an Australian television program that was broadcast on the Seven Network from 1999 until 2005. It began in
a morning timeslot under the name of "The Big Breakfast", before moving to the afternoon to make way for "AMV: All Music Video" and "Sunrise". The program was
presented by four hosts, who hosted the show in a large model bus. The program included segments such as "cool job" and "dare" to amuse younger viewers and to
teach viewers who had outgrown "Play School". It appeared in "K-Zone" magazine to celebrate 500 episodes.
</item 31>

<item 32>
The Challenge (TV series)
Later on, however, the series began using hosts: Eric Nies and Mark Long co-hosted a season, and Jonny Moseley and Dave Mirra hosted various seasons before T.J.
Lavin became the show's regular host by the 11th season.
</item 32>

<item 33>
Rick Leventhal
Richard Gary Leventhal (born January 24, 1960), known professionally as Rick Leventhal, is an American reporter. He has been a senior correspondent for Fox News
Channel based in New York City since June 1997. Before joining Fox, he spent 10 years in local news, reporting and anchoring in markets including Columbia,
South Carolina; Spartanburg, South Carolina; West Palm Beach, Florida; Miami; Chicago; and New York City. He is a graduate of American University in Washington,
D.C., with a B.A. in broadcast journalism.
</item 33>

<item 34>
The Biggest Loser (season 2)
The Biggest Loser (season 2) is the second season of the NBC competitive reality television series entitled "The Biggest Loser". The second season premiered on
September 13, 2005, and like season one features overweight contestants who compete by trying to lose the most weight. The show is hosted by comedian Caroline
Rhea, with Bob Harper and Jillian Michaels joining as the
</item 34>

<item 35>
MacGruder and Loud
This was one of the few failures from Aaron Spelling's production company in its history, since it was picked by ABC to debut right after the Super Bowl in 1985
and was heavily promoted during the game. The promotion resulted in high ratings at first, but the series was cancelled three months into its run, after ranking
40th out of 104 programs that aired that season with an average 15.76 household rating, according to TVTango.com. The ratings decline was blamed on ABC's
repeated changing of the show's timeslot before settling on Monday nights at 10:00 p.m., known as "the graveyard slot."
</item 35>

<item 36>
Calle 7 (season 2)
The second season of Calle 7 began on Monday, August 3 of 2009. The new competitors were presented, and called "Challenging Team", they will team up to compete
against the well known "Team Calle 7" that includes the first season winner Francisco "Chapu" Puelles. The competition system is the same as the one utilized in
the first season; On Mondays and Wednesdays, the two teams compete in three events, each worth 100, 200 and 300 points. The winner of those days is saved from
competing in elimination, while the loser has to compete among themselves on Tuesdays and Thursdays to elect a nominated team member. The elimination
competition is on Fridays, and the loser leaves Calle 7 for ever. This season is formally presented Jean Philippe Cretton as the co-host of Calle 7.
</item 36>

<item 37>
Len Turner
Len Turner is a former news anchor and reporter who appeared regularly on American local television stations from 1990-2008. From 2006-2008, he was an anchor
and a reporter for News 12 New Jersey, a 24-hour all news channel in the New York City metropolitan area. From 2005-2006, he was a reporter for WTXF, the Fox
Broadcasting station in Philadelphia. In 2005, he received an Emmy Award for coverage of spot news from the National Academy of Television Arts and Sciences. He
also has appeared on the following U.S. television stations: KTVI, St. Louis, WPTV-TV West Palm Beach, Florida, WEAR-TV Pensacola, Florida and WUFT-TV
Gainesville, Florida. His work has appeared on the following national networks: CNN, CNN Headline News, CNN.com, The Weather Channel, Fox News Channel, MSNBC.
His work has appeared on local broadcast stations via these feed services: CNN Newsource, NBC NewsChannel, ABC NewsOne, and Fox News Edge.
</item 37>

<item 38>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 38>

<item 39>
KTRP (AM)
KTRP (1450 AM) is a radio station licensed to serve the community of Notus, Idaho, United States. The station is owned by Centro Familiar Cristiano. KTRP is
silent .
</item 39>

<item 40>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 40>

<item 41>
Cheryl Heuton
Cheryl Heuton is an American television writer and producer. Along with her husband and writing partner Nicolas Falacci, she co-created the television series
"Numb3rs" (2005). The couple created the show, a mathematics-centered departure from standard-fare Hollywood programming, to combat anti-intellectualism.
Falacci and Heuton were awarded the Carl Sagan Award for Public Understanding of Science in 2005 and, with "Numb3rs", the National Science Board′s Public
Service Award in 2007. Heuton and Falacci also co-wrote the TV movie "The Arrangement" (2013), an adaptation of Elmore Leonard’s story “When the Women Come Out
to Dance.”
</item 41>

<item 42>
WZRO-LP
WZRO-LP (93.1 FM) was a radio station formerly licensed to Suwannee, Florida, United States. The station was owned by Suwannee River Fishing Association.
</item 42>

<item 43>
Celebrity Big Brother (American TV series)
The main television coverage of Celebrity Big Brother was screened on CBS during the winter of the 2017 -- 18 network television season. CBS decided to schedule
the spin - off during the February 2018 sweeps period to counterprogram NBC's coverage of the 2018 Winter Olympics. Episodes aired on Sundays, Mondays,
Wednesdays, and Fridays with two special episodes on Thursday, February 8 and Saturday, February 24. All episodes aired for one hour and aired from 8: 00 - 9:
00 p.m. EST; the Friday episodes and the season finale, however, ran for two hours each (from 8: 00 - 10: 00 p.m. EST). The live Internet feeds returned for the
American version of Celebrity Big Brother as part of CBS All Access. Alongside the weekly shows on CBS, the companion series Big Brother: After Dark returned on
Pop under the title Celebrity Big Brother: After Dark. The show provided live coverage nightly from inside the House.
</item 43>

<item 44>
Love Around
"Love Around" was filmed entirely on location in Taiwan. Asia FM 92.7, the radio station depicted in the drama is an actual free to air radio station in Taiwan
with its headquarters and broadcasting station in Taoyuan City, Taoyuan County. The building and set used in the drama to depict the radio station is actually
an office building located at 257 Xinhu 2nd Rd., Neihu District, Taipei City, which is only a few blocks from Sanlih's broadcasting headquarters in the Neihu
District of Taipei. The resort that Zhou Zhen owns is the former "Leo Ocean Resort" now called "EHR Hotels & Resorts Yilan", located in Yilan County. The homes
of both main lead characters are located in the newly developed area of Danshui District New Taipei City.
</item 44>

<item 45>
RuPaul's Drag Race (season 6)
RuPaul's Drag Race Season 6 Broadcast from February 24 (2014 - 02 - 24) -- May 19, 2014 (2014 - 05 - 19) Judges RuPaul Michelle Visage Santino Rice Host (s)
RuPaul Broadcaster Logo Competitors 14 Winner Bianca Del Rio Origin New York, NY Runner - up Adore Delano Courtney Act Chronology ◀ Season 6 ▶
</item 45>

<item 46>
Who Wants to Be a Millionaire (American game show)
The original U.S. version aired on ABC from August 16, 1999 to June 27, 2002, and was hosted by Regis Philbin. The daily syndicated version of the show began
airing on September 16, 2002, and was hosted for eleven seasons by Meredith Vieira until May 31, 2013. Later hosts included Cedric the Entertainer in the 2013
-- 14 season, Terry Crews in the following season (2014 -- 15), and Chris Harrison, who began hosting on September 14, 2015.
</item 46>

<item 47>
Lost (TV series)
Lost was filmed on Panavision 35 mm cameras almost entirely on the Hawaiian island of Oahu given the easily accessible, wide diversity of filming locations. The
original island scenes for the pilot were filmed at Mokulē'ia Beach, near the northwest tip of the island. Later beach scenes take place in secluded spots of
the famous North Shore. Cave scenes in the first season were filmed on a sound stage built at a Xerox parts warehouse, which had been empty since an employee
mass shooting took place there in 1999.  In 2006, the sound-stage and production offices moved to the Hawaii Film Office-operated Hawaii Film Studio, where the
sets depicting Season 2's "Swan Station" and Season 3's "Hydra Station" interiors were built.Various urban areas in and around Honolulu are used as stand-ins
for locations around the world, including California, New York, Iowa, Miami, South Korea, Iraq, Nigeria, United Kingdom, Paris, Thailand, Berlin, Maldives, and
Australia.
</item 47>

<item 48>
Linwood Boomer
Linwood Boomer (born October 9, 1955) is a Canadian - American television producer, writer, and former actor. He is known for playing the role of Adam Kendall
on the drama Little House on the Prairie, and for creating the Fox sitcom Malcolm in the Middle.
</item 48>

<item 49>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 49>

<item 50>
Richard Hatch (Survivor contestant)
Richard Holman Hatch Jr (born April 8, 1961) is an American former reality television contestant. In 2000, he won the first season of the CBS reality series
Survivor. He was a contestant on a subsequent All - Stars season of Survivor, on one season of Celebrity Apprentice, and on one season of The Biggest Loser.
</item 50>
=== END ITEM id=000a543178f6f95f ===

=== ITEM id=07de4751ad2758a4 ===
Gold sentences and facts:
Sentence 0: The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster, requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin their duties.
  Fact 0.0: The heads of the executive departments and all other federal agency heads are nominated by the President.
  Fact 0.1: The heads of the executive departments and all other federal agency heads are presented to the Senate for confirmation or rejection by a simple majority.
  Fact 0.2: Before the use of the nuclear option during the 113th US Congress, the nominees could have been blocked by filibuster.
  Fact 0.3: Before the use of the nuclear option during the 113th US Congress, a filibuster would have required cloture to be invoked by a supermajority to further consideration.
  Fact 0.4: If approved, the nominees receive their commission scroll.
  Fact 0.5: If approved, the nominees are sworn in and then begin their duties.
Sentence 1: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats. Republicans defeated five Democratic incumbents:
  Fact 1.0: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015.
  Fact 1.1: The Republicans had not controlled the Senate since January 2007.
  Fact 1.2: The Republicans needed a net gain of at least six seats to obtain a majority.
  Fact 1.3: The Republicans held all of their seats.
  Fact 1.4: The Republicans gained nine Democratic-held seats.
  Fact 1.5: Republicans defeated five Democratic incumbents.
Sentence 2: The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government, composed of the United States Senate and the United States House of Representatives. It met in Washington, D.C. from January 3, 2015, to January 3, 2017, during the final two full years of Barack Obama's presidency. The 2014 elections gave the Republicans control of the Senate (and control of both houses of Congress) for the first time since the 109th Congress. With 248 seats in the House of Representatives and 54 seats in the Senate, this Congress began with the largest Republican majority since the 71st Congress of 1929 -- 1931.
  Fact 2.0: The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government.
  Fact 2.1: The One Hundred Fourteenth United States Congress was composed of the United States Senate and the United States House of Representatives.
  Fact 2.2: The One Hundred Fourteenth United States Congress met in Washington, D.C. from January 3, 2015, to January 3, 2017.
  Fact 2.3: The One Hundred Fourteenth United States Congress met during the final two full years of Barack Obama's presidency.
  Fact 2.4: The 2014 elections gave the Republicans control of the Senate.
  Fact 2.5: The 2014 elections gave the Republicans control of both houses of Congress.
  Fact 2.6: The 2014 elections gave the Republicans control of the Senate for the first time since the 109th Congress.
  Fact 2.7: The One Hundred Fourteenth Congress had 248 seats in the House of Representatives.
  Fact 2.8: The One Hundred Fourteenth Congress had 54 seats in the Senate.
  Fact 2.9: The One Hundred Fourteenth Congress began with the largest Republican majority since the 71st Congress of 1929-1931.

Retrieved items:
<item 1>
Party leaders of the United States Senate
The Constitution designates the Vice President of the United States as President of the United States Senate. The Constitution also calls for a President pro
tempore to serve as the leader of the body when the President of the Senate (the Vice President) is absent. In practice, neither the Vice President nor the
President pro tempore -- customarily the most senior (longest - serving) Senator in the majority party -- actually presides over the Senate on a daily basis;
that task is given to junior Senators of the majority party. Since the Vice President may be of a different party than the majority and is not a member subject
to discipline, the rules of procedure of the Senate give the presiding officer very little power and none beyond the presiding role. For these reasons, it is
the Majority Leader who, in practice, manages the Senate. This is in contrast to the House of Representatives where the elected Speaker of the House has a great
deal of discretionary power and generally presides over votes on bills.
</item 1>

<item 2>
110th United States Congress
The Democratic Party controlled a majority in both chambers for the first time since the end of the 103rd Congress in 1995. Although the Democrats held fewer
than 50 Senate seats, they had an operational majority because the two independent senators caucused with the Democrats for organizational purposes. No
Democratic - held seats had fallen to the Republican Party in the 2006 elections. Democrat Nancy Pelosi became the first woman Speaker of the House. The House
also received the first Muslim (Keith Ellison) and Buddhist (Hank Johnson and Mazie Hirono) members of Congress.
</item 2>

<item 3>
Majority leader
In the United States House of Representatives, the majority leader is elected by U.S. Congressmen in the political party holding the largest number of seats in
the House. While the responsibilities vary depending upon the political climate, the Majority Leader of the United States House of Representatives typically
sets the floor agenda and oversees the committee chairmen.
</item 3>

<item 4>
Party leaders of the United States Senate
The Senate Majority and Minority Leaders are two United States Senators and members of the party leadership of the United States Senate. These leaders serve as
the chief Senate spokespeople for the political parties respectively holding the majority and the minority in the United States Senate, and manage and schedule
the legislative and executive business of the Senate. They are elected to their positions in the Senate by their respective party caucuses, the Senate
Democratic Caucus and the Senate Republican Conference.
</item 4>

<item 5>
Party leaders of the United States House of Representatives
Starting with Republican Nicholas Longworth in 1925, and continued through the Democrats' control of the House from 1931 to 1995, save for Republican majorities
in 1947–49 and 1953–55, all majority leaders have directly ascended to the Speakership brought upon by the retirement of the incumbent. The only exceptions
during this period were Charles A. Halleck who became Republican House leader and Minority Leader from 1959 to 1965, Hale Boggs who died in a plane crash, and
Dick Gephardt who became the Democrats' House leader but as Minority Leader since his party lost control in the 1994 midterm elections. Since 1995, the only
Majority Leader to become Speaker is John Boehner, though indirectly as his party lost control in the 2006 midterms elections. He subsequently served as
Republican House leader and Minority Leader from 2007 to 2011 and then was elected Speaker when the House reconvened in 2011.
</item 5>

<item 6>
Cabinet of the United States
The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or
rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster,
requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin
their duties.
</item 6>

<item 7>
Party leaders of the United States House of Representatives
In addition, the minority leader has a number of other institutional functions. For instance, the minority leader is sometimes statutorily authorized to appoint
individuals to certain federal entities; he or she and the majority leader each name three Members to serve as Private Calendar objectors; he or she is
consulted with respect to reconvening the House per the usual formulation of conditional concurrent adjournment resolutions; he or she is a traditional member
of the House Office Building Commission; he or she is a member of the United States Capitol Preservation Commission; and he or she may, after consultation with
the Speaker, convene an early organizational party caucus or conference. Informally, the minority leader maintains ties with majority party leaders to learn
about the schedule and other House matters and forges agreements or understandings with them insofar as feasible.
</item 7>

<item 8>
Party leaders of the United States Senate
The Senate is currently composed of 51 Republicans, 47 Democrats, and 2 independents, both of whom caucus with the Democrats.
</item 8>

<item 9>
Party leaders of the United States House of Representatives
Party leaders and whips of the United States House of Representatives, also known as floor leaders, are elected by their respective parties in a closed - door
caucus by secret ballot. With the Republicans holding a majority of seats and the Democrats holding a minority, the current leaders are: Majority Leader Kevin
McCarthy, Majority Whip Steve Scalise, Minority Leader Nancy Pelosi, and Minority Whip Steny Hoyer.
</item 9>

<item 10>
Party leaders of the United States House of Representatives
The current Minority Leader Nancy Pelosi, of the United States House of Representatives serves as floor leader of the opposition party, and is the counterpart
to the Majority Leader. Unlike the Majority Leader, the Minority Leader is on the ballot for Speaker of the House during the convening of the Congress. If the
Minority Leader's party takes control of the House, and the party officers are all re-elected to their seats, the Minority Leader is usually the party's top
choice for Speaker for the next Congress, while the Minority Whip is typically in line to become Majority Leader. The Minority Leader usually meets with the
Majority Leader and the Speaker to discuss agreements on controversial issues.
</item 10>
=== END ITEM id=07de4751ad2758a4 ===

=== ITEM id=50375bd50d467094 ===
Gold sentences and facts:
Sentence 0: Mickey's Revue is a 1932 Walt Disney cartoon, directed by Wilfred Jackson, which features Mickey Mouse, Minnie Mouse, Horace Horsecollar and Clarabelle Cow performing a song and dance show.
  Fact 0.0: Mickey's Revue is a 1932 Walt Disney cartoon.
  Fact 0.1: Mickey's Revue was directed by Wilfred Jackson.
  Fact 0.2: Mickey's Revue features Mickey Mouse, Minnie Mouse, Horace Horsecollar and Clarabelle Cow.
  Fact 0.3: In Mickey's Revue, those characters perform a song and dance show.
Sentence 1: Mickey generally appears alongside his girlfriend Minnie Mouse, his pet dog Pluto, his friends Donald Duck and Goofy, and his nemesis Pete, among others (see Mickey Mouse universe). Though originally characterized as a cheeky lovable rogue, Mickey was rebranded over time as a nice guy, usually seen as an honest and bodacious hero. In 2009, Disney began to rebrand the character again by putting less emphasis on his friendly, well-meaning persona and reintroducing the more menacing and stubborn sides of his personality, beginning with the video game "Epic Mickey".
  Fact 1.0: Mickey generally appears alongside his girlfriend Minnie Mouse.
  Fact 1.1: Mickey generally appears alongside his pet dog Pluto.
  Fact 1.2: Mickey generally appears alongside his friend Donald Duck.
  Fact 1.3: Mickey generally appears alongside his friend Goofy.
  Fact 1.4: Mickey generally appears alongside his nemesis Pete.
  Fact 1.5: Mickey generally appears alongside other characters besides these, see Mickey Mouse universe.
  Fact 1.6: Originally, Mickey was characterized as a cheeky lovable rogue.
  Fact 1.7: Over time, Mickey was rebranded as a nice guy.
  Fact 1.8: Mickey was usually seen as an honest and bodacious hero.
  Fact 1.9: In 2009, Disney began to rebrand the character again.
  Fact 1.10: The 2009 rebranding put less emphasis on Mickey's friendly, well-meaning persona.
  Fact 1.11: The 2009 rebranding reintroduced the more menacing and stubborn sides of Mickey's personality.
  Fact 1.12: The 2009 rebranding began with the video game 'Epic Mickey'.

Retrieved items:
<item 1>
Metal Mickey
The character of Metal Mickey first appeared on British television in the ITV children's magazine show "The Saturday Banana," produced by Southern Television in
1978. Humphrey Barclay saw Mickey on Jimmy Savile's 'Jim'll Fix It' television show. Seeing the children chatting in the marketplace with the friendly robot,
this led to the creation of the "Metal Mickey" television show. Within a month the pilot had been video-taped and shortly after this the series went live with
its first six episodes. 41 episodes were made in total, broadcast over three separate seasons between September 1980 and January 1983. The show attracted
viewing figures of around 12 million at its peak. Micky Dolenz, formerly of The Monkees pop group, was brought in to produce and direct the series along with
Nic Phillips and David Crossman.
</item 1>

<item 2>
Mickey Kuhn
Theodore Matthew Michael Kuhn, Jr. (born September 21, 1932), known as Mickey Kuhn, is an American former child actor of the 1930s, 1940s and 1950s. He came to
prominence in 1939 playing Beau Wilkes in Gone with the Wind.
</item 2>

<item 3>
Mickey Mouse
In the spring of 1928, Disney asked Ub Iwerks to start drawing up new character ideas. Iwerks tried sketches of various animals, such as dogs and cats, but none
of these appealed to Disney. A female cow and male horse were also rejected. They would later turn up as Clarabelle Cow and Horace Horsecollar. A male frog was
also rejected. It would later show up in Iwerks' own Flip the Frog series. Walt Disney got the inspiration for Mickey Mouse from a tame mouse at his desk at
Laugh - O - Gram Studio in Kansas City, Missouri. In 1925, Hugh Harman drew some sketches of mice around a photograph of Walt Disney. These inspired Ub Iwerks
to create a new mouse character for Disney. ``Mortimer Mouse ''had been Disney's original name for the character before his wife, Lillian, convinced him to
change it, and ultimately Mickey Mouse came to be. The actor Mickey Rooney claimed that, during his Mickey McGuire days, he met cartoonist Walt Disney at the
Warner Brothers studio, and that Disney was inspired to name Mickey Mouse after him.
</item 3>

<item 4>
Marvel Comics
Walt Disney Parks and Resorts plans on creating original Marvel attractions at their theme parks, with Hong Kong Disneyland becoming the first Disney theme park
to feature a Marvel attraction. Due to the licensing agreement with Universal Studios, signed prior to Disney's purchase of Marvel, Walt Disney World and Tokyo
Disney are barred from having Marvel characters in their parks. However, this only includes characters Universal is currently using, other characters in their
"families" (X-Men, Avengers, Fantastic Four, etc.), and the villains associated with said characters. This clause has allowed Walt Disney World to have meet and
greets, merchandise, attractions and more with other Marvel characters not associated with the characters at Islands of Adventures, such as Star-Lord and Gamora
from Guardians of the Galaxy as well as Baymax and Hiro from Big Hero 6.
</item 4>

<item 5>
Michael T. Scott
Michael T. Scott is an American comedy writer, animation director and creator of the Happy Fatties online cartoon series, which has been featured on several
notable web video sites including, YouTube, Dailymotion, Yahoo! Video, Openfilm, Animation World Network, Crackle, Aniboom, Funny or Die and Newgrounds.
</item 5>

<item 6>
Diane Disney Miller
Diane Marie Disney-Miller (December 18, 1933 – November 19, 2013) was the only biological child of Walt Disney and his wife Lillian Bounds Disney. Diane
co-founded the Walt Disney Family Museum alongside her family. She was president of the Board of Directors of the Walt Disney Family Foundation. The museum,
which opened in 2009, was established to promote and inspire creativity and innovation and celebrate and study the life of Walt Disney.
</item 6>

<item 7>
Allison Fonte
After her stint with "the New Mickey Mouse Club", Allison attended Stanford University and was a founding partner in a creative firm in New York City called
Pompei A.D. She spun off part of that company into Allison Fonte Public Relations, also in New York. Allison attended the New Mouseketeers' reunion in May 2001,
along with eight other 1970s Mouseketeers.
</item 7>

<item 8>
Mickey Mouse
Mickey Mouse is a funny animal cartoon character and the mascot of The Walt Disney Company. He was created by Walt Disney and Ub Iwerks at the Walt Disney
Studios in 1928. An anthropomorphic mouse who typically wears red shorts, large yellow shoes, and white gloves, Mickey is one of the world's most recognizable
characters.
</item 8>

<item 9>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 9>

<item 10>
Jim Halpert
His character serves as the intelligent, mild - mannered straight man role to Michael, although it is also defined by a rivalrous pranking on fellow salesman
Dwight Schrute and a romantic interest in receptionist Pam Beesly, whom he begins dating in the fourth season, marries in the sixth, and has children with in
the sixth and eighth.
</item 10>

<item 11>
Disney Parks, Experiences and Products
Disney Parks, Experiences and Products, Inc., formerly Walt Disney Parks and Resorts Worldwide, Inc. and informally known as Disney Parks, is one of The Walt
Disney Company's four major business segments and a subsidiary. It was founded in 1971, following the opening of Magic Kingdom at Walt Disney World Resort in
Bay Lake, Florida just outside of Orlando, Florida.
</item 11>

<item 12>
Mickey's Revue
Mickey's Revue is a 1932 Walt Disney cartoon, directed by Wilfred Jackson, which features Mickey Mouse, Minnie Mouse, Horace Horsecollar and Clarabelle Cow
performing a song and dance show.
</item 12>

<item 13>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 13>

<item 14>
Adriana Caselotti
Adriana Caselotti Caselotti in 1937 (1916 - 05 - 06) May 6, 1916 Bridgeport, Connecticut, U.S. January 18, 1997 (1997 - 01 - 18) (aged 80) Los Angeles,
California, U.S. Cause of death Respiratory failure from lung cancer Resting place Ashes scattered at Newport Beach, California Nationality American Occupation
Actress, voice actress, singer Years active 1932 -- 1997 Notable work Original voice of Princess Snow White in Disney's Snow White and the Seven Dwarfs (1937)
Spouse (s) Robert Chard (m. 1945 --?; divorced) Norval Mitchell (m. 1952; his death 1972) Dr. Joseph Dana Costigan (m. 1972; his death 1982) Florian St. Pierre
(m. 1989 --?; divorced) Parent (s) Guido Caselotti (father) Maria Orefice (mother) Relatives Louise Caselotti (older sister) Awards Disney Legend (1994)
</item 14>

<item 15>
List of Disney's Beauty and the Beast characters
The Featherduster is a maid of the castle, who is also Lumière's girlfriend. She is transformed into a feather duster as a cause of the Enchantress' spell. She
appears in Beauty and the Beast and Belle's Magical World. She also makes a cameo in Beauty and the Beast: The Enchanted Christmas. There have been some changes
to her name throughout the different shows produced; in the musical, she is called Babette; and in Belle's Magical World, she is called Fifi. In the 2017 live -
action film, she is portrayed by Gugu Mbatha - Raw and is called Plumette and was transformed into a swan - shaped feather duster.
</item 15>

<item 16>
The Mickey Rooney Show
The Mickey Rooney Show (also known as Hey, Mulligan) is an American sitcom that aired from 1954 to 1955 on NBC. The series stars Mickey Rooney (in his first
television role) who was particularly remembered for his starring role in numerous Andy Hardy films made between 1937 and 1958, which overlapped with "Hey
Mulligan".
</item 16>

<item 17>
Building a Building
Building a Building is a 1933 American animated short film produced by Walt Disney Production and released by United Artists. A remake of the 1928 Oswald the
Lucky Rabbit film "Sky Scrappers", the cartoon depicts Mickey Mouse working at a construction site under the supervision of Peg-Leg Pete while Minnie Mouse is
selling box lunches to the workers. It was directed by David Hand, his first directorial assignment at Disney, and features the voices of Walt Disney as Mickey,
Marcellite Garner as Minnie, and Billy Bletcher as Pete.
</item 17>

<item 18>
Mickey Mouse
This claim, however, has been debunked by Disney historian Jim Korkis, since at the time of Mickey Mouse's development, Disney Studios had been located on
Hyperion Avenue for several years, and Walt Disney never kept an office or other working space at Warner Brothers, having no professional relationship with
Warner Brothers, as the Alice Comedies and Oswald cartoons were distributed by Universal.
</item 18>

<item 19>
Howard the Duck (film)
Howard the Duck is a 1986 American comic science fiction film directed by Willard Huyck and starring Lea Thompson, Jeffrey Jones, and Tim Robbins. Based on the
Marvel comic book of the same title, the film was produced by Gloria Katz and written by Huyck and Katz, with George Lucas as executive producer. The screenplay
was originally intended to be an animated film, but the film adaptation became live-action because of a contractual obligation. Although several TV adaptations
of Marvel characters had aired during the preceding 21 years, this was the first theatrically released feature film, coming after the serial Captain America.
</item 19>

<item 20>
The Pointer
The cartoon follows Mickey Mouse as he tries to teach his dog Pluto to be a pointer dog during a quail hunt. It was directed by Clyde Geronimi and features the
voices of Walt Disney as Mickey and Lee Millar as Pluto.
</item 20>

<item 21>
Clarabelle Cow
Clarabelle Cow is a Disney fictional character within the Mickey Mouse universe of characters. Clarabelle Cow was created by Walt Disney and Ub Iwerks in 1928.
Clarabelle is one of Minnie Mouse's best friends and is usually depicted as the girlfriend of Horace Horsecollar, although she has also been paired with Goofy
occasionally (especially in the Super Goof comic book series). Clarabelle has remained a supporting character in the United States; only in Italy has she been
treated as a major character.
</item 21>

<item 22>
Baby Buggy Bunny
Baby Buggy Bunny is a "Merrie Melodies" animated short directed by Chuck Jones and written by Michael Maltese, released in 1954. The story is about a dwarf
gangster named "Babyface" Finster (based on gangster Baby Face Nelson) who, after a clever bank robbery, loses his ill-gotten gains down Bugs Bunny's rabbit
hole, forcing him to don the disguise of an orphan baby to get it back.
</item 22>

<item 23>
Walt Disney World
The Walt Disney World Resort, commonly known as Walt Disney World, or often just as Disney World, is an entertainment complex in Bay Lake and Lake Buena Vista,
Florida, near Orlando and Kissimmee, Florida. Opened on October 1, 1971, the resort is owned and operated by Walt Disney Parks, Experiences and Consumer
Products, a division of The Walt Disney Company. It was initially operated by Walt Disney World Company. The property covers 27,258 acres (43 sq mi; 110 km),
featuring four theme parks, two water parks, twenty - seven themed resort hotels, nine non-Disney hotels, several golf courses, a camping resort, and other
entertainment venues, including the outdoor shopping center Disney Springs.
</item 23>

<item 24>
Mickey's Big Game Hunt
Mickey's Big Game Hunt is a 1928 silent short film in Larry Darmour's "Mickey McGuire" series starring a young Mickey Rooney. Directed by Albert Herman, the
two-reel short was released to theaters on December 23, 1928 by FBO.
</item 24>

<item 25>
Mickey Mouse
Mickey Mouse First appearance Steamboat Willie November 18, 1928 Created by Walt Disney Ub Iwerks Voiced by Walt Disney (1928 -- 1966) Carl W. Stalling (1929)
Clarence Nash (1934) Jimmy MacDonald (1947 -- 1977) Wayne Allwine (1977 -- 2009) Les Perkins (1986 -- 1987) Bret Iwan (2009 -- present) Chris Diamantopoulos
(2013 -- present) (see voice actors) Developed by Floyd Gottfredson Les Clark Fred Moore Information Full name Michael Mouse Aliases Bob Cratchit King Mickey
Mickey (Wizards of Mickey) Species Mouse Gender Male Occupation Detective (MM Mickey Mouse Mystery Magazine) Family Mickey Mouse family Significant other (s)
Minnie Mouse Pet dog Pluto
</item 25>

<item 26>
The Mickey Mouse Club
The Mickey Mouse Club is an American variety television show that aired intermittently from 1955 to 1996 and returned in 2017 to social media. Created by Walt
Disney and produced by Walt Disney Productions, the program was first televised in 1955 by ABC, featuring a regular but ever - changing cast of mostly teen
performers. ABC broadcast reruns weekday afternoons during the 1958 -- 1959 season, airing right after American Bandstand. The show was revived after its
initial 1955 -- 1959 run on ABC, first from 1977 -- 1979 for first - run syndication, again from 1989 -- 1996 as The All - New Mickey Mouse Club (also known to
fans as MMC from 1993 -- 1996) airing exclusively on cable television's The Disney Channel, then rebooted in 2017 with the moniker Club Mickey Mouse airing
exclusively on internet social media.
</item 26>

<item 27>
Mickey Mouse Clubhouse
Wayne Allwine as Mickey Mouse and Martian Mickey (2006 -- 09) Bret Iwan as Mickey Mouse, Martian Mickey, and Count Mickula (2009 -- 16) Russi Taylor as Minnie
Mouse, Martian Minnie, and Quoodles Tony Anselmo as Donald Duck Tress MacNeille as Daisy Duck, Chip, Baby Red Bird, and Mommy Red Bird Bill Farmer as Goofy,
Pluto, Goofbot, and Goofles Rob Paulsen as Toodles
</item 27>

<item 28>
Welcome to Pooh Corner
Welcome to Pooh Corner is a live-action/puppet television series that aired on Disney Channel, featuring the characters from the Winnie the Pooh universe
portrayed by actors in human-sized puppet suits, except Roo, who was originally a traditional puppet. The animatronic costumes used for the characters were
created by Alchemy II, Inc., headed by Ken Forsse who later created Teddy Ruxpin. The show was first aired on April 18, 1983, the day The Disney Channel was
launched. Its timeslot for its early run was at 8:30 a.m. Eastern/Pacific Time, making it the third program of The Disney Channel's 16 (later 18) hour
programming day. Reruns of the show aired on The Disney Channel until at least January 1997.
</item 28>

<item 29>
Winnie-the-Pooh
On 19 February 2007 Disney lost a court case in Los Angeles which ruled their ``misguided claims ''to dispute the licensing agreements with Slesinger, Inc. were
unjustified, but a federal ruling of 28 September 2009, again from Judge Florence - Marie Cooper, determined that the Slesinger family had granted all trademark
and copyright rights to Disney, although Disney must pay royalties for all future use of the characters. Both parties have expressed satisfaction with the
outcome.
</item 29>

<item 30>
Shrek
Mike Myers as Shrek Eddie Murphy as Donkey Cameron Diaz as Princess Fiona John Lithgow as Lord Farquaad Vincent Cassel as ``Monsieur ''Robin Hood Conrad Vernon
as Gingerbread Man Chris Miller as Geppetto / Magic Mirror Cody Cameron as Pinocchio / The Three Little Pigs Simon J. Smith as Three Blind Mice Christopher
Knights as Three Blind Mice and Thelonius Aron Warner as Big Bad Wolf Jim Cummings as Captain of the Guards Kathleen Freeman as Old Woman (Donkey's ex-owner)
Andrew Adamson as Duloc Mascot (a man dressed in a suit that looks like Lord Farquaad) Bobby Block as Baby Bear from the Three Bears Michael Galasso as Peter
Pan Elisa Gabrielli as additional voices
</item 30>

<item 31>
Trollkins
Trollkins is a 1981 animated series produced by Hanna-Barbera Productions that aired for one season on CBS. The show was inspired from "The Dukes of Hazzard"
and "The Smurfs". Essentially a cross between "The Smurfs" (which incidentally premiered the same day, September 12, 1981, in the same time slot at 8:30 ET) and
"The Dukes of Hazzard", it followed the (mis)adventures of Blitz, Pixlee, and Flooky.
</item 31>

<item 32>
Mickey Mouse
Mickey first appeared in the short Plane Crazy, debuting publicly in the short film Steamboat Willie (1928), one of the first sound cartoons. He went on to
appear in over 130 films, including The Band Concert (1935), Brave Little Tailor (1938), and Fantasia (1940). Mickey appeared primarily in short films, but also
occasionally in feature - length films. Ten of Mickey's cartoons were nominated for the Academy Award for Best Animated Short Film, one of which, Lend a Paw,
won the award in 1942. In 1978, Mickey became the first cartoon character to have a star on the Hollywood Walk of Fame.
</item 32>

<item 33>
Walt Disney anthology television series
The original version of the series premiered on ABC on Wednesday, October 27, 1954. The show was broadcast weekly on one of the Big Three television networks
until 1990, a 36 - year span with only a two - year hiatus from 1984 until 1985. The series was broadcast on Sunday for 25 of those years. From 1991 until 1997,
the series aired infrequently.
</item 33>

<item 34>
Meg Griffin
Meg Griffin Family Guy character First appearance 1998 Pilot Pitch of Family Guy (Early version) ``Death Has a Shadow ''(Official version) Created by Seth
MacFarlane Voiced by Lacey Chabert (1999 -- 2000, 2011, 2012) Mila Kunis (1999 -- present) Tara Strong (singing voice) Information Occupation High school
student Family Peter Griffin (father) Lois Griffin (mother) Chris Griffin (brother) Stewie Griffin (brother) Brian Griffin (dog) Spouse (s) Dr. Michael Milano
(ex-fiancé) Nationality American
</item 34>

<item 35>
Mickey Mouse
Mickey generally appears alongside his girlfriend Minnie Mouse, his pet dog Pluto, his friends Donald Duck and Goofy, and his nemesis Pete, among others (see
Mickey Mouse universe). Though originally characterized as a cheeky lovable rogue, Mickey was rebranded over time as a nice guy, usually seen as an honest and
bodacious hero. In 2009, Disney began to rebrand the character again by putting less emphasis on his friendly, well-meaning persona and reintroducing the more
menacing and stubborn sides of his personality, beginning with the video game "Epic Mickey".
</item 35>

<item 36>
Swarovski
Swarovski's figurines are collectible, with a stylized mouse being the very first figurine created. A smaller version of this mouse, now labeled the "replica
mouse", is still sold.
</item 36>

<item 37>
Mickey's Safari in Letterland
Mickey's Safari in Letterland is a 1993 educational Nintendo Entertainment System video game starring the famous cartoon character Mickey Mouse. In this game,
Mickey must collect all of the letters of the alphabet for his museum by going to six different territories (including places inspired by the Yukon and the
Caribbean). There are three levels of difficulty.
</item 37>

<item 38>
Dumbo
BULLET::::- Verna Felton as Elephant Matriarch, the well-meaning but pompous leader of the elephants who is initially cold toward Dumbo. Felton also voices Mrs.
Jumbo, Dumbo's mother, who speaks only once in the film to give Dumbo's name.
</item 38>

<item 39>
Wednesday Addams
In Addams' cartoons, which first appeared in The New Yorker, Wednesday and other members of the family had no names. When the characters were adapted to the
1964 television series, Charles Addams gave her the name ``Wednesday '', based on the well - known nursery rhyme line,`` Wednesday's child is full of woe''. She
is the sister of Pugsley Addams (and, in the movie Addams Family Values, also the sister of Pubert Addams), and she is the only daughter of Gomez and Morticia
Addams.
</item 39>

<item 40>
Sterling Holloway
Sterling Price Holloway Jr. (January 4, 1905 -- November 22, 1992) was an American character actor and voice actor who appeared in over 100 films and 40
television shows. He was also a voice actor for The Walt Disney Company, well known for his distinctive tenor voice, and served as the original voice of the
title character in Walt Disney's Winnie the Pooh.
</item 40>

<item 41>
Walt Disney World
Designed to supplement Disneyland in Anaheim, California, which had opened in 1955, the complex was developed by Walt Disney in the 1960s. ``The Florida Project
'', as it was known, was intended to present a distinct vision with its own diverse set of attractions. Walt Disney's original plans also called for the
inclusion of an`` Experimental Prototype Community of Tomorrow'' (EPCOT), a planned community intended to serve as a test bed for new city living innovations.
After extensive lobbying, the government of Florida created the Reedy Creek Improvement District, a special government district that essentially gave The Walt
Disney Company the standard powers and autonomy of an incorporated city. Walt Disney died on December 15, 1966, during construction of the complex. Without
Disney spearheading the construction, the company created a resort similar to Disneyland, abandoning experimental concepts for a planned community. Magic
Kingdom was the first theme park to open in the complex, in 1971, followed by Epcot in 1982, Disney's Hollywood Studios in 1989, and the most recent, Disney's
Animal Kingdom in 1998.
</item 41>

<item 42>
Copyright Term Extension Act
Since 1990, The Walt Disney Company had lobbied for copyright extension. The legalisation delayed the entry into the public domain of the earliest Mickey Mouse
movies, leading detractors to the nickname ``The Mickey Mouse Protection Act ''.
</item 42>

<item 43>
List of Bewitched characters
Louise Tate (Irene Vernon, and, after Vernon's departure from the show, Kasey Rogers) is Larry's wife and Samantha's closest mortal friend. Louise Tate was
played by Irene Vernon during the first two seasons and then replaced by Kasey Rogers, who wore a short black wig to appear similar to Vernon. According to
Rogers,
</item 43>

<item 44>
Mickey Mouse Disco
Mickey Mouse Disco is an album released by Disneyland Records in 1979. A late entry in the genre of disco, "Mickey Mouse Disco" included disco versions of
Disney songs and Disney-fied versions of disco hits. The album was re-released on CD in 1995, and is currently available for download from iTunes. On April 13,
2019, the original LP was reissued for the annual Record Store Day.
</item 44>

<item 45>
Phantom Blot
The Phantom Blot is a fictional character featured in various media by The Walt Disney Company. He is an enemy of Mickey Mouse. He first appeared in the "Mickey
Mouse" comic strip adventure "Mickey Mouse Outwits the Phantom Blot" by Floyd Gottfredson, which was published in the form of daily strips from May 20 to
September 9, 1939.
</item 45>

<item 46>
Chow Hound
Chow Hound is a Looney Tunes (reissued as a Blue Ribbon Merrie Melodies in 1959) animated short directed by Chuck Jones and written by Michael Maltese. Released
June 16, 1951, the voices are performed by Mel Blanc, Bea Benaderet and John T. Smith.
</item 46>

<item 47>
Dr. Devil and Mr. Hare
Dr. Devil and Mr. Hare is a Warner Bros. "Merrie Melodies" theatrical cartoon short released on March 28, 1964, starring Bugs Bunny and the Tasmanian Devil. It
was directed by Robert McKimson. It was produced by David H. DePatie. The cartoon was animated by Ted Bonnicksen, Warren Batchelder, and George Grandpré. The
cartoon was written by John Dunn.
</item 47>

<item 48>
Secret of the Wings
Mae Whitman as Tinker Bell, a tinker fairy and Periwinkle's twin sister. Lucy Hale as Periwinkle, a frost fairy and Tinker Bell's twin sister. Timothy Dalton as
Lord Milori, the lord of the Winter Woods and Queen Clarion's love interest. Jeff Bennett as Dewey, a frost fairy. Lucy Liu as Silvermist, a water fairy. Raven
- Symone as Iridessa, a light fairy. Megan Hilty as Rosetta, a garden fairy. Pamela Adlon as Vidia, a fast - flying fairy. Angela Bartys as Fawn, an animal
fairy. Matt Lanter as Sled, a frost fairy and Rosetta's love interest. Debby Ryan as Spike, a frost fairy and Periwinkle's best friend. Grey DeLisle as Gliss, a
frost fairy and Periwinkle's secondary best friend. Rob Paulsen as Bobble, a wispy tinker fairy with large glasses and Clank's best friend. Jeff Bennett as
Clank, a large tinker fairy.
</item 48>

<item 49>
Universal Pictures
Universal owned the rights to the "Oswald the Lucky Rabbit" character, although Walt Disney and Ub Iwerks had created Oswald, and their films had enjoyed a
successful theatrical run. After Charles Mintz had unsuccessfully demanded that Disney accept a lower fee for producing the property, Mintz produced the films
with his own group of animators. Instead, Disney and Iwerks created Mickey Mouse who in 1928 stared in the first "sync" sound animated short, Steamboat Willie.
This moment effectively launched Walt Disney Studios' foothold, while Universal became a minor player in film animation. Universal subsequently severed its link
to Mintz and formed its own in-house animation studio to produce Oswald cartoons headed by Walter Lantz.
</item 49>

<item 50>
Sport Goofy in Soccermania
Sport Goofy in Soccermania is an animated television special produced by Walt Disney Feature Animation for The Walt Disney Company. It originally aired May 27,
1987 on NBC. During its television debut it was preceded by a mockumentary showing past Goofy cartoons of him always getting everything wrong, and leading into
the cartoon special where the audience is finally shown a competent, athletic Goofy who is the hero.
</item 50>
=== END ITEM id=50375bd50d467094 ===
