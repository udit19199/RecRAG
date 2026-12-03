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

=== ITEM id=5f840030d69f1851 ===
Gold sentences and facts:
Sentence 0: The Messenger is a 2002 Novel by Markus Zusak, and winner of the 2003 Children's Book Council of Australia Book of the Year Award.
  Fact 0.0: The Messenger is a novel by Markus Zusak.
  Fact 0.1: The Messenger was published in 2002.
  Fact 0.2: The Messenger won the 2003 Children's Book Council of Australia Book of the Year Award.
Sentence 1: Thirty nations sent competitors, which was the highest number of participants at a Winter Games. New Zealand and Portugal took part in the Winter Olympic Games for the first time. Australia, Germany, and Japan returned after a 16-year absence. South Korea, Liechtenstein, and Turkey competed in 1948 but did not participate in the 1952 Games.
  Fact 1.0: Thirty nations sent competitors to the Games.
  Fact 1.1: The Games had the highest number of participants at a Winter Games.
  Fact 1.2: New Zealand took part in the Winter Olympic Games for the first time.
  Fact 1.3: Portugal took part in the Winter Olympic Games for the first time.
  Fact 1.4: Australia returned to the Winter Olympic Games after a 16-year absence.
  Fact 1.5: Germany returned to the Winter Olympic Games after a 16-year absence.
  Fact 1.6: Japan returned to the Winter Olympic Games after a 16-year absence.
  Fact 1.7: South Korea competed in 1948 but did not participate in the 1952 Games.
  Fact 1.8: Liechtenstein competed in 1948 but did not participate in the 1952 Games.
  Fact 1.9: Turkey competed in 1948 but did not participate in the 1952 Games.
Sentence 2: During summer months -- from the last Sunday in September until the first Sunday in April -- daylight saving time is observed and clocks are advanced one hour. New Zealand Daylight Time (NZDT) is 13 hours ahead of UTC, and Chatham Daylight Time (CHADT) 13 hours 45 minutes ahead.
  Fact 2.0: During summer months, from the last Sunday in September until the first Sunday in April, daylight saving time is observed.
  Fact 2.1: During summer months, from the last Sunday in September until the first Sunday in April, clocks are advanced one hour.
  Fact 2.2: New Zealand Daylight Time (NZDT) is 13 hours ahead of UTC.
  Fact 2.3: Chatham Daylight Time (CHADT) is 13 hours 45 minutes ahead of UTC.
Sentence 3: The Book Thief is a 2013 World War II war drama film directed by Brian Percival and starring Geoffrey Rush, Emily Watson, and Sophie Nélisse. The film is based on the 2005 novel The Book Thief by Markus Zusak and adapted by Michael Petroni. The film is about a young girl living with her adoptive German family during the Nazi era. Taught to read by her kind - hearted foster father, the girl begins ``borrowing ''books and sharing them with the Jewish refugee being sheltered by her foster parents in their home. The film features a musical score by Oscar - winning composer John Williams.
  Fact 3.0: The Book Thief is a 2013 World War II war drama film.
  Fact 3.1: The Book Thief film was directed by Brian Percival.
  Fact 3.2: The Book Thief film stars Geoffrey Rush, Emily Watson, and Sophie Nélisse.
  Fact 3.3: The Book Thief film is based on the 2005 novel The Book Thief by Markus Zusak.
  Fact 3.4: The Book Thief film was adapted by Michael Petroni.
  Fact 3.5: The film is about a young girl living with her adoptive German family during the Nazi era.
  Fact 3.6: The young girl is taught to read by her kind-hearted foster father.
  Fact 3.7: The young girl begins 'borrowing' books and sharing them with the Jewish refugee being sheltered by her foster parents in their home.
  Fact 3.8: The film features a musical score by Oscar-winning composer John Williams.

Retrieved items:
<item 1>
Daylight saving time in the United States
In the U.S., daylight saving time starts on the second Sunday in March and ends on the first Sunday in November, with the time changes taking place at 2: 00
a.m. local time. With a mnemonic word play referring to seasons, clocks ``spring forward, fall back ''-- that is, in springtime the clocks are moved forward
from 2: 00 a.m. to 3: 00 a.m. and in fall they are moved back from 2: 00 a.m. to 1: 00 a.m. Daylight saving time lasts for a total of 34 weeks (238 days) every
year, about 65% of the entire year.
</item 1>

<item 2>
Daylight saving time
Start and end dates vary with location and year. Since 1996 European Summer Time has been observed from the last Sunday in March to the last Sunday in October;
previously the rules were not uniform across the European Union. Starting in 2007, most of the United States and Canada observe DST from the second Sunday in
March to the first Sunday in November, almost two-thirds of the year. The 2007 US change was part of the Energy Policy Act of 2005; previously, from 1987
through 2006, the start and end dates were the first Sunday in April and the last Sunday in October, and Congress retains the right to go back to the previous
dates now that an energy-consumption study has been done. Proponents for permanently retaining November as the month for ending DST point to Halloween as a
reason to delay the change in order to allow extra daylight for the evening of October 31.
</item 2>

<item 3>
Daylight saving time by country
Australia Oceania Austral / South First Sunday October First Sunday April Main article: Daylight saving time in Australia DST used only in Australian Capital
Territory, Jervis Bay Territory, New South Wales, Victoria, Tasmania, South Australia and Lord Howe Island.
</item 3>

<item 4>
Time in New Zealand
During summer months -- from the last Sunday in September until the first Sunday in April -- daylight saving time is observed and clocks are advanced one hour.
New Zealand Daylight Time (NZDT) is 13 hours ahead of UTC, and Chatham Daylight Time (CHADT) 13 hours 45 minutes ahead.
</item 4>

<item 5>
The Book Thief (film)
The Book Thief is a 2013 World War II war drama film directed by Brian Percival and starring Geoffrey Rush, Emily Watson, and Sophie Nélisse. The film is based
on the 2005 novel The Book Thief by Markus Zusak and adapted by Michael Petroni. The film is about a young girl living with her adoptive German family during
the Nazi era. Taught to read by her kind - hearted foster father, the girl begins ``borrowing ''books and sharing them with the Jewish refugee being sheltered
by her foster parents in their home. The film features a musical score by Oscar - winning composer John Williams.
</item 5>

<item 6>
Daylight saving time in Australia
The choice of whether to use daylight saving time (DST) in Australia is a matter for the individual states and territories. However, during World War I and
World War II all states and territories had daylight saving. In 1968 Tasmania became the first state since the war to practise daylight saving. In 1971, New
South Wales, Victoria, Queensland, South Australia, and the Australian Capital Territory followed Tasmania by observing daylight saving. Western Australia and
the Northern Territory did not. Queensland abandoned daylight saving time in 1972. Queensland and Western Australia have observed daylight saving over the past
40 years from time to time on trial bases.
</item 6>

<item 7>
Daylight saving time
The war's end swung the pendulum back. Farmers continued to dislike DST, and many countries repealed it after the war. Britain was an exception: it retained DST
nationwide but over the years adjusted transition dates for several reasons, including special rules during the 1920s and 1930s to avoid clock shifts on Easter
mornings. The US was more typical: Congress repealed DST after 1919. President Woodrow Wilson, like Willett an avid golfer, vetoed the repeal twice but his
second veto was overridden. Only a few US cities retained DST locally thereafter, including New York so that its financial exchanges could maintain an hour of
arbitrage trading with London, and Chicago and Cleveland to keep pace with New York. Wilson's successor Warren G. Harding opposed DST as a "deception".
Reasoning that people should instead get up and go to work earlier in the summer, he ordered District of Columbia federal employees to start work at 08:00
rather than 09:00 during summer 1922. Some businesses followed suit though many others did not; the experiment was not repeated.
</item 7>

<item 8>
The Book Thief (film)
The Book Thief Theatrical release poster Directed by Brian Percival Produced by Karen Rosenfelt Ken Blancato Screenplay by Michael Petroni Trudy White (novel)
Based on The Book Thief by Markus Zusak Starring Geoffrey Rush Emily Watson Sophie Nélisse Narrated by Roger Allam Music by John Williams Cinematography Florian
Ballhaus Edited by John Wilson Production company Fox 2000 Pictures Sunswept Entertainment Studio Babelsberg TSG Entertainment Distributed by 20th Century Fox
Release date October 3, 2013 (2013 - 10 - 03) (Mill Valley Film Festival) November 27, 2013 (2013 - 11 - 27) (United States) Running time 130 minutes Country
United States Germany Language English German Budget $19 million Box office $76.6 million
</item 8>

<item 9>
British Summer Time
BST begins at 01: 00 GMT on the last Sunday of March and ends at 01: 00 GMT (02: 00 BST) on the last Sunday of October. Since 22 October 1995, the starting and
finishing times of daylight saving time across the European Union have been aligned -- for instance Central European Summer Time begins and ends on the same
Sundays at exactly the same time (that is, 02: 00 CET, which is 01: 00 GMT). Between 1972 and 1995, BST began and ended at 02: 00 GMT on the third Sunday in
March (or second Sunday when Easter fell on the third) and fourth Sunday in October.
</item 9>

<item 10>
Daylight saving time in the United States
Daylight saving time starts on the second Sunday in March and ends on the first Sunday in November, with the time changes taking place at 2: 00 a.m. local time.
With a mnemonic word play referring to seasons, clocks ``spring forward, fall back ''-- that is, in springtime the clocks are moved forward from 2: 00 a.m. to
3: 00 a.m. and in fall they are moved back from 2: 00 a.m. to 1: 00 a.m. Daylight saving time lasts for a total of 34 weeks (238 days) every year, about 65% of
the entire year.
</item 10>
=== END ITEM id=5f840030d69f1851 ===

=== ITEM id=c968647025395e86 ===
Gold sentences and facts:
Sentence 0: The original U.S. version aired on ABC from August 16, 1999 to June 27, 2002, and was hosted by Regis Philbin. The daily syndicated version of the show began airing on September 16, 2002, and was hosted for eleven seasons by Meredith Vieira until May 31, 2013. Later hosts included Cedric the Entertainer in the 2013 -- 14 season, Terry Crews in the following season (2014 -- 15), and Chris Harrison, who began hosting on September 14, 2015.
  Fact 0.0: The original U.S. version of the show aired on ABC from August 16, 1999 to June 27, 2002.
  Fact 0.1: The original U.S. version of the show was hosted by Regis Philbin.
  Fact 0.2: The daily syndicated version of the show began airing on September 16, 2002.
  Fact 0.3: The daily syndicated version of the show was hosted for eleven seasons by Meredith Vieira until May 31, 2013.
  Fact 0.4: Later hosts included Cedric the Entertainer in the 2013–14 season.
  Fact 0.5: Terry Crews was the host in the following season, 2014–15.
  Fact 0.6: Chris Harrison began hosting the show on September 14, 2015.
Sentence 1: The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes, Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and was later syndicated to cable television for rebroadcast.
  Fact 1.0: The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film.
  Fact 1.1: The Wild Women of Chastity Gulch was directed by Philip Leacock.
  Fact 1.2: The Wild Women of Chastity Gulch starred Priscilla Barnes, Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany, and Lisa Whelchel.
  Fact 1.3: The Wild Women of Chastity Gulch was executive produced by Aaron Spelling.
  Fact 1.4: The Wild Women of Chastity Gulch premiered on ABC on October 31, 1982.
  Fact 1.5: The Wild Women of Chastity Gulch was later syndicated to cable television for rebroadcast.
Sentence 2: Aaron Spelling (April 22, 1923 – June 23, 2006) was an American film and television producer. Some of his works include the TV programs Charlie's Angels (1976–81), The Love Boat (1977–86), Hart to Hart (1979–84), Dynasty (1981–89), Beverly Hills, 90210 (1990–2000), 7th Heaven (1996–2007), and Charmed (1998–2006). He also served as producer of Mod Squad (1968-1973), The Rookies (1972-1976), and Sunset Beach (1997-1999).
  Fact 2.0: Aaron Spelling was born on April 22, 1923.
  Fact 2.1: Aaron Spelling died on June 23, 2006.
  Fact 2.2: Aaron Spelling was an American film and television producer.
  Fact 2.3: Aaron Spelling's works include the TV program Charlie's Angels (1976–81).
  Fact 2.4: Aaron Spelling's works include the TV program The Love Boat (1977–86).
  Fact 2.5: Aaron Spelling's works include the TV program Hart to Hart (1979–84).
  Fact 2.6: Aaron Spelling's works include the TV program Dynasty (1981–89).
  Fact 2.7: Aaron Spelling's works include the TV program Beverly Hills, 90210 (1990–2000).
  Fact 2.8: Aaron Spelling's works include the TV program 7th Heaven (1996–2007).
  Fact 2.9: Aaron Spelling's works include the TV program Charmed (1998–2006).
  Fact 2.10: Aaron Spelling served as producer of Mod Squad (1968–1973).
  Fact 2.11: Aaron Spelling served as producer of The Rookies (1972–1976).
  Fact 2.12: Aaron Spelling served as producer of Sunset Beach (1997–1999).

Retrieved items:
<item 1>
Free Sh!t Men
Free Sh!t Men is a TV reality show devised by Stephen Wools and Josh Lefers that originated in the Melbourne, Australia. The show is produced by Channel V
Australia, Big Dog Productions and WTFN. The show is known for its stunts, reality and comedic premises.
</item 1>

<item 2>
Ex on the Beach (American TV series)
Ex on the Beach Genre Reality game show Presented by Romeo Miller Country of origin United States Original language (s) English No. of seasons No. of episodes
10 Production Location (s) Hilo, Hawaii Release Original network MTV Original release April 19, 2018 (2018 - 04 - 19) -- present Chronology Related shows Are
You the One? The Bachelor The Bachelorette Bad Girls Club Big Brother The Challenge Vanderpump Rules External links Website
</item 2>

<item 3>
Taylor Armstrong
Taylor Armstrong Armstrong at the 2012 GQ Men of the Year Awards Shana Lynette Hughes (1971 - 06 - 10) June 10, 1971 (age 46) Independence, Kansas, United
States Residence Beverly Hills, California, United States Other names Shana Taylor, Shana Ford, Taylor Ford Occupation Television personality, philanthropist
Years active 2010 -- present Known for The Real Housewives of Beverly Hills Spouse (s) Russell Armstrong (2005 -- 2011; his death) John Bluher (2014 -- present)
Children
</item 3>

<item 4>
Walker, Texas Ranger
Name Portrayed by Occupation Seasons Pilot 5 6 7 8 Cordell Walker Chuck Norris Texas Ranger Main James Trivette Clarence Gilyard Texas Ranger Main Alexandra
Cahill Sheree J. Wilson Assistant District Attorney Main CD Parker Gailard Sartain former Texas Ranger, bar owner Main Noble Willingham Main Raymond Firewalker
Floyd Westerman, Apesanahkwat Walker's uncle Main Guest Trent Malloy Jimmy Wlcek karate instructor, private detective Recurring Main Carlos Sandoval Marco
Sanchez police detective Recurring Main Francis Gage Judson Mills Texas Ranger Main Sydney Cooke Nia Peeples Texas Ranger Main
</item 4>

<item 5>
List of Little House on the Prairie characters
Name Seasons No. of episodes Portrayer Character summary Almanzo Wilder 6 -- 9 65 Dean Butler Farmer; Laura's husband (season 7); Rose's father; Nicknamed
``Manly ''by Laura Adam Kendall 4 -- 8 35 Linwood Boomer Teacher of the blind; Mary's husband (season 5) Adam Kendall Jr. 6 Unknown Adam and Mary's son; dies in
fire with Alice Garvey Jenny Wilder 9 18 Shannen Doherty Almanzo's niece, whom he gets custody of after his brother / her father Royal dies Rose Wilder 8 -- 9
17 Jennifer and Michele Steffin Almanzo and Laura's daughter Eliza Jane Wilder 6 -- 8 14 Lucy Lee Flippin Teacher; Almanzo's older sister
</item 5>

<item 6>
Hell's Kitchen (American season 2)
Season 2 of Hell's Kitchen was cast during November 2005, started on June 12, 2006 and concluded on August 14, 2006. The winner was Heather West. Her prize was
the position of executive chef at the Red Rock Resort Spa and Casino in Las Vegas with a salary of $250,000, where she worked as chef at the Terra Rossa
Restaurant.
</item 6>

<item 7>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom starting with season 3) is an American comedy - drama television series developed by
Marti Noxon for the American cable network Bravo. Based on the Girlfriends' Guides book series by Vicki Iovine, the series revolves around Abby McCarthy, a self
- help author who finds solace in new friends and adventures as she faces an impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett,
Necar Zadegan and Paul Adelstein co-star. Janeane Garofalo was part of the main cast for the first seven episodes of season 1 before departing the cast. She was
replaced in episode 8 with Alanna Ubach. Retta recurred during the show's second season before being promoted to the main cast at the start of season 3.
</item 7>

<item 8>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 8>

<item 9>
The Mother (How I Met Your Mother)
Tracy McConnell (colloquial: ``The Mother '') is the title character from the CBS television sitcom How I Met Your Mother. The show, narrated by Future Ted,
tells the story of how Ted Mosby met The Mother. Tracy McConnell appears in 8 episodes from`` Lucky Penny'' to ``The Time Travelers ''as an unseen character;
she was first seen fully in`` Something New'' and was promoted to a main character in season 9. The Mother is played by Cristin Milioti.
</item 9>

<item 10>
Seed of Chucky
Brad Dourif as the voice of Chucky Jennifer Tilly as herself / the voice of Tiffany Billy Boyd as the voice of Glen Beans El - Balawi as Human Glen Kristina
Hewitt as Human Glenda Redman as himself Hannah Spearritt as Joan John Waters as Pete Peters Jason Flemyng as himself / Santa Steve Lawton as Stan Tony Gardner
as himself Rebecca Santos as Fulvia Keith - Lee Castle as Bill ``Psychs ''Sykes Paul Grossman as Little Boy Simon James Morgan as Richard Stephanie Chambers as
Claudia's mom Betty Simons - Denville as Claudia
</item 10>

<item 11>
Who Wants to Be a Millionaire?
Who Wants to Be a Millionaire? (informally Millionaire) is an international television game show franchise of British origin, created by David Briggs, Mike
Whitehill and Steven Knight. In its format, currently owned and licensed by Sony Pictures Television, large cash prizes are offered for correctly answering a
series of multiple - choice questions of increasing (or, in some cases, random) difficulty. The maximum cash prize (in the original British version) was one
million pounds. Most international versions offer a top prize of one million units of the local currency.
</item 11>

<item 12>
Borat's Television Programme
Borat's Television Programme is a two-part compilation spin-off of "Da Ali G Show" by British television station Channel 4. The show features Borat Sagdiyev (,
) in the United States learning about the local culture and customs, much in the vein of the later movie "Borat: Cultural Learnings of America for Make Benefit
Glorious Nation of Kazakhstan". The two episodes contain Borat and Brüno segments from "Ali G in da USA", along with new and unseen interviews and shenanigans.
</item 12>

<item 13>
The Biggest Loser (season 1)
The Biggest Loser (season 1) is the first season of the NBC reality television series entitled "The Biggest Loser", which premiered on October 19, 2004. The
show features overweight contestants competing to lose the largest percentage of their body weight and receive the title of 'Biggest Loser,' along with a
$250,000 grand prize. The first season featured twelve contestants divided into two teams of six players. The teams were each led by a personal trainer, Bob
Harper with the Blue Team and Jillian Michaels with the Red Team. The first season was hosted by Caroline Rhea.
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
The Wild Women of Chastity Gulch
The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes,
Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and
was later syndicated to cable television for rebroadcast.
</item 15>

<item 16>
Chasing News
Chasing News with Bill Spadea (formerly Chasing New Jersey and Chasing News) is a news and talk show program broadcast by WWOR-TV, a MyNetworkTV O&O based in
Secaucus, New Jersey and serving New York City, and sister to Fox flagship station WNYW-TV. The program airs nightly at 11 PM on WWOR and is rerun on WNYW and
its sister station, WTXF-TV.
</item 16>

<item 17>
The Young and the Restless
The Young and the Restless (often abbreviated as Y&R) is an American television soap opera created by William J. Bell and Lee Phillip Bell for CBS. The show is
set in a fictionalized version of Genoa City, Wisconsin. First broadcast on March 26, 1973, "The Young and the Restless" was originally broadcast as half-hour
episodes, five times a week. The show expanded to one-hour episodes on February 4, 1980. In 2006, the series began airing encore episodes weeknights on SOAPnet
until 2013, when it moved to TVGN (now Pop). As of July 1, 2013, Pop still airs the encore episodes on weeknights. The series is also syndicated
internationally.
</item 17>

<item 18>
The Million Dollar Drop
The Million Dollar Drop is a game show which airs on Nine Network in Australia and is based on the UK series "The Million Pound Drop Live". However, unlike the
original UK version, it is not broadcast live, and there are several changes to the format. The show premiered on 21 March 2011 and is hosted by Eddie McGuire.
</item 18>

<item 19>
Mobil 1 The Grid
Mobil 1 The Grid is a motorsport magazine show, which airs on Channel 4 in the United Kingdom on Saturday mornings (the first six episodes were shown on Friday
nights), and is repeated during the following week on Motors TV. It is also broadcast on CBS Sports Network in North America, and Fox Sports 3 in Latin America.
The show is narrated by Eddy Temple-Morris and Charlie Brougham, and supported by lubricant Mobil 1. It is produced by Sunset + Vine. The show first aired in
March 2009, and there were 26 weekly shows during the first year. In 2013, this increased to 30 episodes supported, by a new website which hosts exclusive
online features.
</item 19>

<item 20>
Chris Harrison
Christopher Bryan Harrison (born July 26, 1971) is an American television and game show host, best known for his role as host of the ABC reality television
dating show, The Bachelor since 2002, and its spin - offs The Bachelorette since 2003, Bachelor Pad from 2010 to 2012, Bachelor in Paradise since 2014, the
first season of Bachelor in Paradise: After Paradise in 2015, Bachelor Live in 2016, and The Bachelor Winter Games in 2018. He has also served as the host of
the syndicated version of Who Wants to Be a Millionaire? since 2015.
</item 20>

<item 21>
Glory Johnson
Glory Johnson (born July 27, 1990) is an American-born Montenegrin basketball forward for the Dallas Wings of the Women's National Basketball Association
(WNBA). Born in Colorado Springs, Colorado, she went to Webb School Of Knoxville and played collegiately for the University of Tennessee Lady Vols. She
represents the Montenegro national team internationally.
</item 21>

<item 22>
Celebrity Big Brother (American TV series)
The main television coverage of Celebrity Big Brother was screened on CBS during the winter of the 2017 -- 18 network television season. CBS decided to schedule
the spin - off during the February 2018 sweeps period to counterprogram NBC's coverage of the 2018 Winter Olympics. Episodes aired on Sundays, Mondays,
Wednesdays, and Fridays with two special episodes on Thursday, February 8 and Saturday, February 24. All episodes aired for one hour and aired from 8: 00 - 9:
00 p.m. EST; the Friday episodes and the season finale, however, ran for two hours each (from 8: 00 - 10: 00 p.m. EST). The live Internet feeds returned for the
American version of Celebrity Big Brother as part of CBS All Access. Alongside the weekly shows on CBS, the companion series Big Brother: After Dark returned on
Pop under the title Celebrity Big Brother: After Dark. The show provided live coverage nightly from inside the House.
</item 22>

<item 23>
Jamie Gold
Jamie M. Gold (born August 25, 1969) is an American television producer, a talent agent, and poker player, based in Malibu, California. He is known for winning
the 2006 World Series of Poker (WSOP) Main Event and currently divides his time between his activities as president of production for the entertainment company,
Buzznation and poker competition, primarily major tournaments. His 2006 WSOP victory is the fourth largest single payout in poker tournament history.
</item 23>

<item 24>
Anne Aston
Anne Aston (born Anne Lloyd, 1 January 1948 in Glasgow, Scotland) is an actress and television presenter best known as the hostess of "The Golden Shot" in the
late 1960s and early 1970s.
</item 24>

<item 25>
Camilla Luddington
Luddington has worked mainly in the United States. In February 2011, the Daily Mail described her as ``on the path to fame and fortune after being cast as
Catherine Middleton in William & Kate: The Movie, a TV movie about the relationship between Prince William and Catherine`` Kate ''Middleton. Luddington joined
the cast of the Showtime comedy - drama series Californication for its fifth season, playing a nanny. She also joined the cast of season five of the HBO vampire
drama True Blood, as Claudette Crane, a faerie. In July 2012, Luddington joined the cast of Grey's Anatomy as Dr. Jo Wilson in a recurring role. In June 2013 it
was announced that she would be a series regular from season ten onward. In October 2012, Camilla appeared on a Halloween special of E!'s popular fashion
programme, Fashion Police, alongside a panel of Joan Rivers, Kelly Osbourne, George Kotsiopoulos and Kris Jenner.
</item 25>

<item 26>
Margaret Blair Young
Margaret Blair Young (born 1955) is an American author, filmmaker, and writing instructor who taught for thirty years at Brigham Young University.
</item 26>

<item 27>
Randi Mayem Singer
Randi Mayem Singer earned her undergraduate degree in political science at the University of California, Berkeley, before pursuing a career in broadcast
journalism. Before selling her first script, Singer worked as a news reporter for KMEL San Francisco and as a news anchor for LA radio stations KRLA, KRTH and
KFI, using the pseudonym Randi Allison.
</item 27>

<item 28>
WGCK-FM
WGCK-FM is a Contemporary Christian-formatted broadcast radio station licensed to Coeburn, Virginia, serving Dickenson and Wise counties in Virginia and Letcher
County in Kentucky. WGCK-FM is owned and operated by Letcher County Broadcasting, Inc.
</item 28>

<item 29>
Vladimír Čech
In 1977 Vladimír Čech graduated from the Theatre Faculty of the Academy of Performing Arts acting field and then played in Petr Bezruč Theatre in Ostrava, the
Silesian Theatre in Opava, Ostrava State Theatre, the Český Těšín Theatre, Oldřich Stibor State Theatre in Olomouc (today Moravian Theatre) and in the East
Bohemia Theatre in Pardubice. From 1990 to 1992 he worked as a member of the Czech National Council. Since 1999 he was a freelance actor, a member of File City
theatres in Prague. He was also a host of the Czech version of Who Wants to Be a Millionaire? called Chcete být milionářem?, where he worked until September
2003. In 2008, Česká televize made a documentary series "Na vrcholky hor s Vladimírem Čechem" with Vladimír Čech as the main character. On ČT he was the
moderator of the program "Barvy života".
</item 29>

<item 30>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 30>

<item 31>
Thrill of a Lifetime
Thrill of a Lifetime is a television reality series (before that term was coined) created by Sidney M. Cohen (who also directed many of the episodes) and Willie
Stein. It was telecast from 1981 to 1988 in Canada on the CTV network. "Thrill of a Lifetime" gave viewers the chance to live their dreams, with thrills ranging
from daredevil adventures to the romantic. The program was hosted by Doug Paulson, with Teri Austin joining as co-host later in its run. One of the program's
more notable episodes was in its first season, when it arranged for an aspiring model named Shannon Tweed to pose for Playboy, which led to her becoming 1982's
Playmate of the Year and launching an acting career.
</item 31>

<item 32>
Amy McKenzie
Amy McKenzie (born August 2, 1959 in Appleton, Wisconsin) is an American producer, director, and actress. She is one of the founders of the New Age Vaudeville
theatre company and the Third Avenue Playhouse.
</item 32>

<item 33>
The Mother (How I Met Your Mother)
Tracy McConnell (colloquial: ``The Mother '') is the title character from the CBS television sitcom How I Met Your Mother. The show, narrated by Future Ted (Bob
Saget), tells the story of how Ted Mosby (Josh Radnor) met The Mother. Tracy McConnell appears in eight episodes, from`` Lucky Penny'' to ``The Time Travelers
'', as an unseen character; she was first seen fully in`` Something New'' and was promoted to a main character in season 9. The Mother is played by Cristin
Milioti.
</item 33>

<item 34>
Johnny, You're Wanted
Johnny, You're Wanted is a 1956 British crime B-movie, directed by Vernon Sewell and starring John Slater. The film features famous strongwoman Joan Rhodes
performing her stage act.
</item 34>

<item 35>
Can't Pay? We'll Take It Away!
The first series introduces five initial cast members: Paul Bohill, Steve Pinner, Mike Allonby, Terry Jones, and Steve Wood. The day after the broadcast of the
first programme, Allonby died aged 47 at his home in Wales. Both Jones and Wood subsequently only appeared in the first series, with Bohill and Pinner (High
Court Solutions) the only two cast members who went on to appear in series two. The first three episodes became the most watched programme on the channel that
week, with episodes four and five placing at second and third, respectively.
</item 35>

<item 36>
Heather Morgan
Heather Morgan is an American actress and comedian. She was a cast member and writer on "The Dana Carvey Show", writing and performing such notable skits as
Jenny and First Ladies as Dogs, the latter being called "one of the two or three funniest things on the show" by writer and producer Robert Smigel. Morgan
wrote, produced and starred in the movie "Bark!" which was nominated for a Grand Jury Prize at the 2002 Sundance Film Festival. She is an alum of The
Groundlings.
</item 36>

<item 37>
The Naked Wine Show
Sterling has blogged for and hosted "The Naked Wine Show" since 2008 and has written for the show in Canada's "National Post" newspaper about her travels to
wine destinations like France's Blois and Chaumont.
</item 37>

<item 38>
The Gossip Game
The Gossip Game is an American reality television series on VH1 that debuted on April 1, 2013, and chronicles the lives of seven media personalities who cover
the urban entertainment market and reside in New York City. Cast member Vivian Billings confirmed via her blog in June 2013 that the series will not be
returning for a second season.
</item 38>

<item 39>
The Chisholms
"The Chisholms" is akin to the unsuccessful 1977 NBC venture, "The Oregon Trail". In that series, Rod Taylor's character of Evan Thorpe, a widowed father,
leaves Illinois in 1842 to seek a new life for his three children in Oregon.
</item 39>

<item 40>
List of Family Guy cast members
Mila Kunis voices Meg Griffin. Kunis won the role after auditions and a slight rewrite of the character, in part due to her performance on That '70s Show.
MacFarlane called Kunis back after her first audition, instructing her to speak slower, and then told her to come back another time and enunciate more. Once she
claimed that she had it under control, MacFarlane hired her. Kunis described her character as ``the scapegoat ''. She further explained,`` Meg gets picked on a
lot. But it's funny. It's like the middle child. She is constantly in the state of being an awkward 14 - year - old, when you're kind of going through puberty
and what - not. She's just in a perpetual mode of humiliation. And it's fun.''
</item 40>

<item 41>
Crook & Chase
Crook & Chase is an American television talk show hosted by Lorianne Crook and Charlie Chase, focusing primarily but not exclusively on country music.
</item 41>

<item 42>
RuPaul's Drag Race (season 6)
RuPaul's Drag Race Season 6 Broadcast from February 24 (2014 - 02 - 24) -- May 19, 2014 (2014 - 05 - 19) Judges RuPaul Michelle Visage Santino Rice Host (s)
RuPaul Broadcaster Logo Competitors 14 Winner Bianca Del Rio Origin New York, NY Runner - up Adore Delano Courtney Act Chronology ◀ Season 6 ▶
</item 42>

<item 43>
Meg Griffin
Meg debuted on television when Family Guy debuted on Fox on January 31, 1999, with the episode ``Death Has a Shadow ''. Originally voiced by Lacey Chabert
during the first season, she has been voiced by Mila Kunis since season 2, although Chabert returned to voice Meg in`` Yug Ylimaf'' and ``Back to the Pilot ''.
</item 43>

<item 44>
Marla Adams
Marla Adams (born August 28, 1938; Ocean City, New Jersey) is an American television actress, best known for her roles as Belle Clemens on The Secret Storm,
from 1968 to 1974, and as Dina Abbott Mergeron on The Young and the Restless. As Belle Clemens, she was the show's reigning villainess for the last years of its
run, stopping at almost nothing to destroy the life of the show's leading heroine, Amy Ames. Like Vicky and Dorian later on One Life to Live, the two rivals
were at one time related through marriage. As Dina Abbott on The Young and the Restless from 1983 to 1986, in 1991 and again in 1996, she caused major
disruptions in the lives of her three children and ex-husband John Abbott and his wife Jill. She reprised her role as Dina for three episodes on The Young and
the Restless in 2008 when Katharine Chancellor was presumed dead. In May 2017, Adams returned to The Young and the Restless. The following March, Adams'
performance garnered her an Emmy Nomination for Best Supporting Actress.
</item 44>

<item 45>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 45>

<item 46>
Len Turner
Len Turner is a former news anchor and reporter who appeared regularly on American local television stations from 1990-2008. From 2006-2008, he was an anchor
and a reporter for News 12 New Jersey, a 24-hour all news channel in the New York City metropolitan area. From 2005-2006, he was a reporter for WTXF, the Fox
Broadcasting station in Philadelphia. In 2005, he received an Emmy Award for coverage of spot news from the National Academy of Television Arts and Sciences. He
also has appeared on the following U.S. television stations: KTVI, St. Louis, WPTV-TV West Palm Beach, Florida, WEAR-TV Pensacola, Florida and WUFT-TV
Gainesville, Florida. His work has appeared on the following national networks: CNN, CNN Headline News, CNN.com, The Weather Channel, Fox News Channel, MSNBC.
His work has appeared on local broadcast stations via these feed services: CNN Newsource, NBC NewsChannel, ABC NewsOne, and Fox News Edge.
</item 46>

<item 47>
Jaime Murray
Jaime Murray (born 21 July 1976) is an English actress, known for playing Stacie Monroe in the BBC series Hustle and Lila West in the Showtime series Dexter.
She is also known for her recurring roles as Gaia in the Starz miniseries Spartacus: Gods of the Arena, as Olivia Charles in The CW series Ringer, as Helena G.
Wells in the Syfy series Warehouse 13, as Stahma Tarr in the Syfy series Defiance, and as the Black Fairy in Once Upon a Time.
</item 47>

<item 48>
Big Chuck and Lil' John
Charles "Big Chuck" Schodowski (born June 28, 1934) and "Lil' John" Rinaldi (born January 20, 1946) – together commonly known as Big Chuck and Lil' John – are a
duo of entertainers who served as late-night horror hosts of The Big Chuck and Lil' John Show on television station WJW in Cleveland, Ohio from 1979 to 2007. In
addition to hosting a movie with a live audience, they also performed original sketch comedy routines. At the end of each sketch was a very distinctive laugh
(see external links section below) voiced by comedian/actor Jay Lawrence, who was a disc jockey for KYW radio in Cleveland during the early 1960s.
</item 48>

<item 49>
The Tea Ladies
The series was produced by the same company that at the time was producing Australian versions of UK comedy shows "Father, Dear Father" and "Doctor in the
House". The producer of these programs, William G. Stewart, had earlier produced a pilot episode for a UK situation comedy series based on a group of tea ladies
and resurrected the concept as "The Tea Ladies" in Australia.
</item 49>

<item 50>
Peggy Wehmeyer
Margaret "Peggy" Wehmeyer (born 1955) is an American journalist who served for seven years as the religion correspondent on the ABC news television network,
before becoming the host and editor of World Vision Report.
</item 50>

<item 51>
Aaron Spelling
Aaron Spelling (April 22, 1923 – June 23, 2006) was an American film and television producer. Some of his works include the TV programs Charlie's Angels
(1976–81), The Love Boat (1977–86), Hart to Hart (1979–84), Dynasty (1981–89), Beverly Hills, 90210 (1990–2000), 7th Heaven (1996–2007), and Charmed
(1998–2006). He also served as producer of Mod Squad (1968-1973), The Rookies (1972-1976), and Sunset Beach (1997-1999).
</item 51>

<item 52>
Just Men!
Just Men! is an American game show that aired on NBC Daytime from January 3 to April 1, 1983. The show starred Betty White, who won an Emmy award for her work
on the show, with Steve Day announcing.
</item 52>

<item 53>
Brittany Petros
Brittany Petros (born September 9, 1974) is an American actress, producer, and television personality. She first rose to fame as a cast member on the first
season of the reality-television competition "Big Brother" (2000), and has since gone on to appear as an actress in various roles. She has also done extensive
work in production and casting roles.
</item 53>

<item 54>
The Gospel Bill Show
The Gospel Bill Show is a Christian-values based television show that was produced by Willie George Ministries from June 4, 1981 to May 12, 1993. (Later
episodes were titled as Adventures in Dry Gulch but featured the same characters and premise.)
</item 54>

<item 55>
Linda Cardellini
Linda Edna Cardellini / kɑːrdɛlɪni / kar - DEL - i - NEE (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and
Geeks, Samantha Taggart on ER, Velma Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series
Mad Men, Meg Rayburn on the Netflix original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for
voicing roles in animated projects such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity
Falls, and Megan in Sanjay and Craig.
</item 55>

<item 56>
Aurora Teagarden
Bruce Dawson as John Queensland, an active member of the Real Murders Club who shares Aurora's passion to solve murders and later starts dating Aurora's mother
</item 56>

<item 57>
Ex on the Beach (British series 7)
The seventh series of Ex on the Beach, a British television programme is expected to begin on 20 June 2017 on MTV. The series was confirmed on 26 February 2017.
The group of cast for this series include Geordie Shore stars Chloe Ferry and Marty McKenna, Love Island contestants Max Morley and Josh Ritchie, as well as
Beauty School Cop Outs cast member Savannah Kemplay. Star of series five David Hawley also featured in this series. Marty and Josh had also previously appeared
in the third and sixth series of the show respectively.
</item 57>

<item 58>
Mishael Morgan
Marie - Charms Mishael Morgan (born July 15, 1986) known professionally as Mishael Morgan, is a Trinidadian - Canadian actress known for the role of Hilary
Curtis on CBS Daytime soap opera, The Young and the Restless.
</item 58>

<item 59>
When Love Comes to Town (TV series)
When Love Comes to Town is an Australian dating reality television series that first aired on the Nine Network on 20 May 2014. The series is hosted by Natalie
Gruzlewski, who previously also hosted a similar series The Farmer Wants a Wife.
</item 59>

<item 60>
Linda Evans
Linda Evans (born Linda Evenstad on November 18, 1942), is an American actress known primarily for her roles on television. In the 1960s, she gained notice for
playing Audra Barkley, the daughter of Victoria Barkley (played by Barbara Stanwyck) in the Western television series, The Big Valley (1965 -- 1969). However,
she is most prominently known for the role of Krystle Carrington, the devoted wife of Blake Carrington (played by John Forsythe) in the 1980s ABC prime time
soap opera Dynasty, a role she played from 1981 to 1989.
</item 60>

<item 61>
The Goddess of Sagebrush Gulch
The Goddess of Sagebrush Gulch is a 1912 American short silent Western film directed by D. W. Griffith and starring Blanche Sweet.
</item 61>

<item 62>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 62>

<item 63>
Jaime Murray
Jaime Murray (born 21 July 1976) is an English actress, known for playing Stacie Monroe in the BBC series Hustle (2004 -- 2012), Lila West in the Showtime
series Dexter (2007), Gaia in the Starz miniseries Spartacus: Gods of the Arena (2011), Olivia Charles in The CW series Ringer (2011 -- 2012), Helena G. Wells
in the Syfy series Warehouse 13 (2010 -- 2014), Stahma Tarr in the Syfy series Defiance (2013 -- 2015), Fiona / the Black Fairy in the ABC series Once Upon a
Time (2016 -- 2017) and Antoinette in the CW series The Originals (2018).
</item 63>

<item 64>
The Challenge (TV series)
The Challenge (originally known as Road Rules: All Stars, followed by Real World / Road Rules Challenge) is a reality game show on MTV that is spun off from the
network's two reality shows, Real World and Road Rules. It features alumni from these two shows, in addition to first - time cast members called 'Fresh Meat',
alumni from Are You the One?, and relatives of these cast members called 'Bloodlines', competing against one another for a cash prize. The Challenge is
currently hosted by T.J. Lavin. The series premiered on June 1, 1998. The title of the show was originally Road Rules: All Stars before it was renamed Real
World / Road Rules Challenge by the show's 2nd season, then later abridged to simply The Challenge by the show's 19th season. The series initially used no hosts
but instead a former cast member who had been kicked off his or her season, providing assignments as ``Mr. ''or`` Ms. Big'' (David ``Puck ''Rainey, David
Edwards, and Gladys Sanabria served this role).
</item 64>

<item 65>
La Ferme Célébrités
La Ferme Célébrités is the French version of the international TV show "The Farm", produced in France by Endemol and broadcast on TF1. A certain number of
B-List celebrities (about 14) appear on it. The show was running in 2004 and 2005, then in 2010. It was hosted by Christophe Dechavanne and Patrice Carmouze in
2004 and 2005 . The farm was located in Visan, Vaucluse in the first seasons. For the season 3, the farm is located in South Africa, Benjamin Castaldi (who
hosted the French Pop Idol and the French Big Brother, "Secret Story") and Jean-Pierre Foucault (Miss France and Who wants to be a millionaire?) are the new
hosts.
</item 65>

<item 66>
The Biggest Loser (season 2)
The Biggest Loser (season 2) is the second season of the NBC competitive reality television series entitled "The Biggest Loser". The second season premiered on
September 13, 2005, and like season one features overweight contestants who compete by trying to lose the most weight. The show is hosted by comedian Caroline
Rhea, with Bob Harper and Jillian Michaels joining as the
</item 66>

<item 67>
Pamela Adlon
Pamela Fionna Adlon (née Segall; born July 9, 1966) is an American actress, voice actress, screenwriter, producer, and director. Adlon voiced Bobby Hill on King
of the Hill, for which she won an Emmy Award, and the title character from the Pajama Sam video games. She is also known for playing Dolores in Grease 2 and
Ashley Spinelli on the animated series Recess, and for her appearances on Californication and Louie, on which she is also a consulting producer. Adlon currently
stars in and writes the FX comedy television series Better Things, which has won a Peabody Award, which she co-created with Louis C.K.
</item 67>

<item 68>
Catherine Bach
Catherine Bach (born Catherine Bachman; March 1, 1954) is an American actress. She is known for playing Daisy Duke in the television series The Dukes of Hazzard
and Margo Dutton in African Skies. In 2012, she joined the cast of the CBS soap opera The Young and the Restless as Anita Lawson.
</item 68>

<item 69>
Jesse Stone: Lost in Paradise
Tom Selleck as Jesse Stone Mackenzie Foy as Jenny Luke Perry as Richard, the ``Boston Ripper ''Leslie Hope as Lt. Sydney Greenstreet William Devane as Dr. Dix
William Sadler as Gino Fish Amelia Rose Blaire as Charlotte / Amelia Hope Gloria Reuben as Thelma Gleffey Al Sapienza as Bruce Davies Tara Yelland as Mavis
Davies Alex Carter as Detective Dan Leary Christine Tizzard as Amanda Kohl Sudduth as Luther`` Suitcase'' Simpson Kerri Smith as Sister Mary John Ned the Dog as
Steve
</item 69>

<item 70>
The Challenge (TV series)
Later on, however, the series began using hosts: Eric Nies and Mark Long co-hosted a season, and Jonny Moseley and Dave Mirra hosted various seasons before T.J.
Lavin became the show's regular host by the 11th season.
</item 70>

<item 71>
Wild Case Files
Wild Case Files is a documentary television series that premiered in the United Kingdom in July 2006 on the National Geographic Channel.
</item 71>

<item 72>
Tammy Leitner
Tamara Leitner (born July 3, 1972 in San Diego, California) is an investigative TV reporter and former reality television contestant.
</item 72>

<item 73>
Valley Girls
``Valley Girls ''provides insight on the mysterious past of character Lily van der Woodsen (played by Kelly Rutherford as an adult and Brittany Snow as a
teenager) through a series of flashbacks to her life as a teenager in the 1980s. In the past, Lily runs away from her wealthy parents to live in the San
Fernando Valley with her sister Carol Rhodes (Krysten Ritter), the black sheep of the family. In the present, Lily's daughter Serena van der Woodsen (Blake
Lively) rebels against her mother while her classmates prepare for the Prom. The episode introduces the main cast of Valley Girls as guest actors.
</item 73>

<item 74>
Jacqueline MacInnes Wood
Jacqueline MacInnes Wood (born 17 April 1987) is a Canadian actress, disc jockey, singer and television host. She is best known for portraying Olivia Castle in
Final Destination 5 and Steffy Forrester in The Bold and the Beautiful, the latter earning her two Daytime Emmy Award nominations in 2012 and 2013.
</item 74>

<item 75>
Jess Walton
Jess Walton (born February 18, 1949) is an American actress, best known for her role as Jill Abbott on the CBS soap opera, The Young and the Restless.
</item 75>

<item 76>
Amy Farrington
Amy Farrington (born September 20, 1966) is an American actress and model that is best known for her role as Stacey Devers on "The Michael Richards Show". She
was born in Boston, Massachusetts but raised in Garland, a suburb of Dallas, Texas. After attending a musical theatre conservatory program, she worked in local
and regional theatres before moving to Chicago. In Chicago, she performed at several theaters including The Bailwick Repertory, The Court Theatre and the
Steppenwolf Theatre. Twenty plays later, she moved to Los Angeles. Her first job was as a series regular in a pilot for NBC, followed by the series, "The
Michael Richards Show" (2000), for the same network. She then went on to star in pilots for several networks and guest-starred and recurred on numerous sitcoms
including "Will & Grace" (1998), "Just Shoot Me!" (1997), "Malcolm in the Middle" (2000), "Two and a Half Men" (2003), "The King of Queens" (1998) and "The New
Adventures of Old Christine" (2006). Young Sheldon (2018).
</item 76>

<item 77>
I Love Money
I Love Money is an American reality television series airing on VH1 and produced by 51 Minds Entertainment, a subsidiary of Endemol, and is a spin-off of
"Flavor of Love", "Charm School", "I Love New York", "Rock of Love", "Real Chance of Love", "For the Love of Ray J", "Daisy of Love" and "Megan Wants a
Millionaire". Former contestants on these shows compete in physical and mental challenges, aiming for a $250,000 grand prize. Created by executive producers
Cris Abrego and Mark Cronin.
</item 77>

<item 78>
Josh Flagg
He is an original cast member on the show "Million Dollar Listing Los Angeles" on the Bravo television network. The show follows young real estate agents in Los
Angeles as they sell high-end homes. Flagg has been recognized by "The Wall Street Journal" as one of the top-ranked agents in California and nationally by
sales volume and as a top 25 real estate agent by "The Hollywood Reporter".
</item 78>

<item 79>
Cash Cab (American game show)
Cash Cab Title card for both Canadian and U.S. versions Genre Game show Created by Adam Wood Presented by Ben Bailey (New York version) Beth Melewski (Chicago
version) Country of origin United States Original language (s) English No. of seasons 6 Production Producer (s) Lion Television Running time 24 -- 26 minutes
Release Original network Discovery Channel Original release December 5, 2005 (2005 - 12 - 05) -- April 18, 2012 (2012 - 04 - 18) Chronology Related shows Cash
Cab External links Official website dsc.discovery.com/fansites/cashcab/cashcab.html
</item 79>

<item 80>
Who Wants to Be a Superhero?
Who Wants to Be a Superhero? was a super hero genre reality TV series broadcast on the Sci Fi Channel produced by Nash Entertainment and POW! Entertainment. The
show was created by Stan Lee and Nash Entertainment. a junior version of the show was broadcast on BBC Two/CBBC in the UK.
</item 80>

<item 81>
Richard Hatch (Survivor contestant)
Richard Holman Hatch Jr (born April 8, 1961) is an American former reality television contestant. In 2000, he won the first season of the CBS reality series
Survivor. He was a contestant on a subsequent All - Stars season of Survivor, on one season of Celebrity Apprentice, and on one season of The Biggest Loser.
</item 81>

<item 82>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 82>

<item 83>
Miss USA 1989
Miss USA 1989, the 38th Miss USA pageant, was televised live from the Mobile Civic Center Theatre in Mobile, Alabama on February 28, 1989. At the conclusion of
the final competition, Gretchen Polhemus of Texas was crowned by outgoing titleholder Courtney Gibbs. She was the fifth consecutive Miss Texas USA to win the
pageant.
</item 83>

<item 84>
Charlie's Angels
Actor Character Seasons Years 5 Kate Jackson Sabrina Duncan Main 1976 -- 1979 Farrah Fawcett Jill Munroe Main Guest 1976 -- 1977 Jaclyn Smith Kelly Garrett Main
1976 -- 1981 Cheryl Ladd Kris Munroe Main 1977 -- 1981 Shelley Hack Tiffany Welles Main 1979 -- 1980 Tanya Roberts Julie Rogers Main 1980 -- 1981 David Doyle
John Bosley Main 1976 -- 1981 John Forsythe (voice) Charles ``Charlie ''Townsend Main 1976 -- 1981
</item 84>

<item 85>
Sheree J. Wilson
Sheree Julienne Wilson (born December 12, 1958) is an American actress, producer, businesswoman, and model. She is best known for her roles as April Stevens
Ewing on the American primetime television series Dallas (1986 -- 1991) and as Alex Cahill - Walker on the television series Walker, Texas Ranger (1993 --
2001).
</item 85>

<item 86>
Cheryl Heuton
Cheryl Heuton is an American television writer and producer. Along with her husband and writing partner Nicolas Falacci, she co-created the television series
"Numb3rs" (2005). The couple created the show, a mathematics-centered departure from standard-fare Hollywood programming, to combat anti-intellectualism.
Falacci and Heuton were awarded the Carl Sagan Award for Public Understanding of Science in 2005 and, with "Numb3rs", the National Science Board′s Public
Service Award in 2007. Heuton and Falacci also co-wrote the TV movie "The Arrangement" (2013), an adaptation of Elmore Leonard’s story “When the Women Come Out
to Dance.”
</item 86>

<item 87>
Who Wants to Be a Millionaire (American game show)
The original U.S. version aired on ABC from August 16, 1999 to June 27, 2002, and was hosted by Regis Philbin. The daily syndicated version of the show began
airing on September 16, 2002, and was hosted for eleven seasons by Meredith Vieira until May 31, 2013. Later hosts included Cedric the Entertainer in the 2013
-- 14 season, Terry Crews in the following season (2014 -- 15), and Chris Harrison, who began hosting on September 14, 2015.
</item 87>

<item 88>
Jenny Slate
Jenny Sarah Slate (born March 25, 1982) is an American comedian, actress, voice actress and author, best known for her role as Donna Stern in Obvious Child, as
well as being the co-creator of the Marcel the Shell with Shoes On short films and children's book series. She is also known for being a cast member on Saturday
Night Live for the 2009 / 10 season and for her appearances in shows such as House of Lies, Married, Parks and Recreation, Bob's Burgers, Hello Ladies, Kroll
Show, and Girls.
</item 88>

<item 89>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom in season 3, Girlfriends' Guide to Bossing Up in season 4, and Girlfriends' Guide to
Ever After in season 5) is an American comedy-drama television series developed by Marti Noxon for the American cable network Bravo. Based on the "Girlfriends'
Guides" book series by Vicki Iovine, the series revolves around Abby McCarthy, a self-help author who finds solace in new friends and adventures as she faces an
impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett and Necar Zadegan co-star. Janeane Garofalo was part of the main cast for the
first seven episodes of season 1 before departing the cast. She was replaced in episode 8 with Alanna Ubach. Paul Adelstein co-starred as a main cast member for
the first two seasons, before being reduced to a recurring character for the third and fifth seasons. Retta recurred during the show's second season before
being promoted to the main cast at the start of season 3.
</item 89>

<item 90>
Linda Cardellini
Linda Edna Cardellini (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and Geeks, Samantha Taggart on ER, Velma
Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series Mad Men, Meg Rayburn on the Netflix
original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for voicing roles in animated projects
such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity Falls, and Megan in Sanjay and
Craig.
</item 90>

<item 91>
Danica McKellar
Danica Mae McKellar (born January 3, 1975) is an American actress, voice actress, mathematics writer, and education advocate. She played Kevin Arnold's on - off
girlfriend Winnie Cooper in the television series The Wonder Years.
</item 91>

<item 92>
Jacqueline MacInnes Wood
Jacqueline MacInnes Wood (born 17 April 1987) is a Canadian actress, disc jockey, singer and television host. She portrayed Olivia Castle in the film Final
Destination 5 and Steffy Forrester in TV soap opera The Bold and the Beautiful, the latter earning her three Daytime Emmy Award nominations in 2012, 2013 and
2018.
</item 92>

<item 93>
The Biggest Loser (season 16)
The Biggest Loser: Glory Days is the sixteenth season of The Biggest Loser which premiered on September 11, 2014 on NBC. Bob Harper and Dolvett Quince returned
as trainers, while Jillian Michaels decided to leave the show. There are two new trainers this season: Jessie Pavelka and Jennifer Widerstrom. This season, the
contestants are all former athletes including former National Football League players and Olympic Gold medalists. The contestants competed to win a $250,000
prize which was awarded to Toma Dobrosavljevic, the contestant with the highest percentage of weight loss.
</item 93>

<item 94>
Miss USA 1982
The pageant was won by Terri Utley of Arkansas, who was crowned by outgoing titleholder Kim Seelbrede of Ohio. Utley was the first – and to date only – woman
from Arkansas to win the Miss USA title, and went on to place as 4th runner-up at Miss Universe 1982.
</item 94>

<item 95>
Melbourne
Television shows are produced in Melbourne, most notably Neighbours, Kath & Kim, Winners and Losers, Offspring, Underbelly , House Husbands, Wentworth and Miss
Fisher's Murder Mysteries, along with national news-based programs such as The Project, Insiders and ABC News Breakfast. Melbourne is also known as the game
show capital of Australia; productions such as Million Dollar Minute, Millionaire Hot Seat and Family Feud are all based in Melbourne. Reality television
productions such as Dancing with the Stars, MasterChef, The Block and The Real Housewives of Melbourne are all filmed in and around Melbourne.
</item 95>

<item 96>
Whose Line Is It Anyway? (American TV series)
Whose Line Is It Anyway? Genre Comedy Created by Dan Patterson Mark Leveson Presented by Drew Carey Aisha Tyler Starring Ryan Stiles Colin Mochrie Wayne Brady
Country of origin United States Original language (s) English No. of seasons 14 No. of episodes 314 (list of episodes) Production Running time 22 minutes
Production company (s) Hat Trick Productions Warner Bros. Television Angst Productions Warner Horizon Television Release Original network ABC (1998 -- 2004) ABC
Family (2005 -- 2007) The CW (2013 --) Picture format 4: 3 (ABC) HDTV 1080i (The CW) Original release August 5, 1998 (1998 - 08 - 05) -- present Chronology
Related shows Whose Line Is It Anyway? (UK TV series) External links Website
</item 96>

<item 97>
Valley Girls
"Valley Girls" is the twenty-fourth episode of the second season of The CW television series "Gossip Girl". The episode served as a backdoor pilot for a
potential "Gossip Girl" spin-off series set in the 1980s, entitled "Valley Girls". The episode was directed by Mark Piznarski and written by Josh Schwartz and
Stephanie Savage (this was the first episode of the series since "Much 'I Do' About Nothing" to be co-written by Schwartz). It was filmed on location in New
York City, New York and in Los Angeles, California. References to elements of 1980s popular culture were heavily accentuated in the episode, which the producers
hoped would bridge the generation gap between the characters and audience. "Valley Girls" aired on the CW in the United States on May 11, 2009 and was viewed
live by an audience of 2.31 million Americans. Although the episode received generally positive reviews, the spin-off series was not picked up.
</item 97>

<item 98>
The Race Race
The Race Race was a 2008 radio show on Australia-wide radio station Triple J by Australian comedian team The Chaser. It was hosted by Chaser members Craig
Reucassel and Chris Taylor, with guest appearances from fellow Chaser member Chas Licciardello. The show directly commented on the 2008 United States
presidential election.
</item 98>

<item 99>
Sally Struthers
Sally Anne Struthers (born July 28, 1947) is an American actress, spokeswoman and activist. She played the roles of Gloria Stivic, the daughter of Archie and
Edith Bunker (played by Carroll O'Connor and Jean Stapleton) on All in the Family, for which she won two Emmy awards, and Babette on Gilmore Girls. She was the
voice of Charlene Sinclair on the ABC sitcom Dinosaurs and Rebecca Cunningham on the Disney animated series TaleSpin.
</item 99>

<item 100>
Ex on the Beach (British TV series)
The seventh series of the show began on 20 June 2017. This series was filmed on location on the island of Bali in Indonesia. The series was confirmed on 26
February 2017. The cast members for the series were confirmed on 23 May 2017 which include Geordie Shore stars Chloe Ferry and Marty McKenna, Love Island
contestants Max Morley and Josh Ritchie, as well as Beauty School Cop Outs cast member Savannah Kemplay. Marty and Josh had previously appeared in the third and
sixth series of the show respectively.
</item 100>
=== END ITEM id=c968647025395e86 ===
