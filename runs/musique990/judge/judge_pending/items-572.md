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

=== ITEM id=cdef5509f44e3865 ===
Gold sentences and facts:
Sentence 0: Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01 - 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November 17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008 (2008 - 11 - 14) 7 31 February 20, 2009 (2009 - 02 - 20) October 16, 2009 (2009 - 10 - 16) 8 25 February 19, 2010 (2010 - 02 - 19) November 12, 2010 (2010 - 11 - 12) 9 35 January 14, 2011 (2011 - 01 - 14) November 11, 2011 (2011 - 11 - 11) 10 35 January 13, 2012 (2012 - 01 - 13) November 16, 2012 (2012 - 11 - 16) 11 35 January 18, 2013 (2013 - 01 - 18) November 22, 2013 (2013 - 11 - 22) 12 35 January 17, 2014 (2014 - 01 - 17) November 21, 2014 (2014 - 11 - 21) 13 35 January 9, 2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 35 January 20, 2017 (2017 - 01 - 20) November 17, 2017 (2017 - 11 - 17) 16 TBA January 19, 2018 (2018 - 01 - 19) TBA
  Fact 0.0: The season table lists seasons with episode counts, first aired dates, and last aired dates.
  Fact 0.1: One season had 20 episodes, first aired February 21, 2003, and last aired September 26, 2003.
  Fact 0.2: One season had 23 episodes, first aired January 16, 2004, and last aired November 5, 2004.
  Fact 0.3: One season had 23 episodes, first aired February 18, 2005, and last aired November 4, 2005.
  Fact 0.4: One season had 24 episodes, first aired February 17, 2006, and last aired November 17, 2006.
  Fact 0.5: One season had 24 episodes, first aired February 16, 2007, and last aired November 2, 2007.
  Fact 0.6: One season had 27 episodes, first aired January 11, 2008, and last aired November 14, 2008.
  Fact 0.7: One season had 31 episodes, first aired February 20, 2009, and last aired October 16, 2009.
  Fact 0.8: One season had 25 episodes, first aired February 19, 2010, and last aired November 12, 2010.
  Fact 0.9: One season had 35 episodes, first aired January 14, 2011, and last aired November 11, 2011.
  Fact 0.10: One season had 35 episodes, first aired January 13, 2012, and last aired November 16, 2012.
  Fact 0.11: One season had 35 episodes, first aired January 18, 2013, and last aired November 22, 2013.
  Fact 0.12: One season had 35 episodes, first aired January 17, 2014, and last aired November 21, 2014.
  Fact 0.13: One season had 35 episodes, first aired January 9, 2015, and last aired November 20, 2015.
  Fact 0.14: One season had 38 episodes, first aired January 15, 2016, and last aired November 11, 2016.
  Fact 0.15: One season had 35 episodes, first aired January 20, 2017, and last aired November 17, 2017.
  Fact 0.16: One season had TBA episodes, first aired January 19, 2018, with its last airing to be announced (TBA).
Sentence 1: The New New Rules: A Funny Look At How Everybody But Me Has Their Head Up Their Ass is a book by Bill Maher. It is the sequel to his 2005 book, "". The book was published in late 2011 by Blue Rider Press, an imprint of Penguin Books.
  Fact 1.0: The New New Rules: A Funny Look At How Everybody But Me Has Their Head Up Their Ass is a book by Bill Maher.
  Fact 1.1: The New New Rules is the sequel to Bill Maher's 2005 book.
  Fact 1.2: The New New Rules was published in late 2011.
  Fact 1.3: The New New Rules was published by Blue Rider Press.
  Fact 1.4: Blue Rider Press is an imprint of Penguin Books.

Retrieved items:
<item 1>
Talking Tom and Friends (TV series)
Talking Tom and Friends is an animated web series by Outfit7 Limited, based on the media franchise of the same name. The show is produced by the Austrian
animation - studio 'arx anima'. It was released on YouTube in 2015. Turner Broadcasting System Europe have acquired the UK television rights to Talking Tom and
Friends, and the show premiered on Boomerang UK on 5 September 2016 and on POP UK in March 2018. The second season aired on 15 June 2017, and the third season
began airing on 10 May 2018.
</item 1>

<item 2>
MLB Tonight
MLB Tonight is the signature program that airs on MLB Network and is simulcast on MLB Network Radio. The show offers complete coverage of all Major League
Baseball games from 6pm ET till 1am ET during the regular season, and gives news from all 30 MLB teams during the offseason. It is taped live in Studio 3 of the
MLB Network facility in Secaucus, New Jersey, but also features segments taped in Studio 42. The program aired from the beginning of Spring Training to the end
of the World Series and was replaced in the offseason by "Hot Stove", until it started to air in the offseason, and "Hot Stove" became MLB Network's weekday
morning show. The show won the Sports Emmy Award for best Daily Outstanding Studio Show for 2010, 2011, 2012, 2014 and 2015.
</item 2>

<item 3>
Time in New Zealand
During summer months -- from the last Sunday in September until the first Sunday in April -- daylight saving time is observed and clocks are advanced one hour.
New Zealand Daylight Time (NZDT) is 13 hours ahead of UTC, and Chatham Daylight Time (CHADT) 13 hours 45 minutes ahead.
</item 3>

<item 4>
Shades of Blue (TV series)
In March 2017, the series was renewed for a third season. NBC later announced in April 2018 that this would be the final season, and that it would consist of 10
episodes. The third and final season premiered on June 17, 2018, and the series finale aired on August 19, 2018.
</item 4>

<item 5>
MLB The Show 18
MLB The Show 18 is a baseball video game by SIE San Diego Studio and published by Sony Interactive Entertainment, based on Major League Baseball (MLB). It is
the thirteenth entry of the MLB: The Show franchise, and was released worldwide on March 27, 2018, for PlayStation 4. Aaron Judge is featured as the cover star
for the U.S. version, while Marcus Stroman is on the cover of the Canadian version. A limited amount of people were invited to a closed alpha, which began on
December 22, 2017, until December 26, 2017, to test the online servers. Those who pre-ordered the game received access to the game 4 days early, able to pick up
their copy of the game on March 23, 2018.
</item 5>

<item 6>
The Real World: Cancun
The Real World: Cancun is the twenty-second season of MTV's reality television series "The Real World", which focuses on a group of diverse strangers living
together for several months in a different city each season, as cameras follow their lives and interpersonal relationships. It is the only season of "The Real
World" to be filmed in Mexico.
</item 6>

<item 7>
Dancing with the Stars (American season 24)
Episode Air date Rating / Share (18 -- 49) Viewers (millions) 18 -- 49 rank (Weekly) DVR 18 -- 49 DVR Viewers (millions) Total 18 -- 49 Total Viewers ``Week 1:
Premiere ''March 20, 2017 2.1 7 12.09 6 (tied) N / A 2.18 N / A 14.27`` Week 2'' March 27, 2017 1.7 6 11.12 11 (tied) N / A N / A N / A N / A ``Week 3: Vegas
Night ''April 3, 2017 1.5 5 10.47 13 (tied) N / A N / A N / A N / A`` Week 4: Most Memorable Year Night'' April 10, 2017 1.6 6 10.31 6 (tied) N / A 1.85 N / A
12.16 5 ``Week 5: Disney Night ''April 17, 2017 1.
</item 7>

<item 8>
Tim Long
Tim Long (born June 14, 1969) is a comedy writer born in Brandon, Manitoba, Canada. Tim calls Exeter, Ontario, Canada his home town and has written for "The
Simpsons", "Politically Incorrect", "Spy Magazine" and the "Late Show with David Letterman". Currently credited as a consulting producer on "The Simpsons", Long
was - until Season 20 - credited as an executive producer. His work has also recently appeared in the New York Times and The New Yorker. He also wrote the
episode "Mr Roboto" for YTV's "Mr. Young".
</item 8>

<item 9>
This Is Us
Most episodes feature a storyline taking place in the present (2016 -- 2018, contemporaneous with airing) and a storyline taking place at a set time in the
past; but some episodes are set in one time period or use multiple flashback time periods. Flashbacks often focus on Jack and Rebecca c. 1980 both before and
after their babies' birth, or on the family when the Big Three are children (at least ages 8 -- 10) or adolescents; these scenes usually take place in
Pittsburgh, where the Big Three are born and raised. Various other time periods and locations have also served as settings. Recently, the show has flashed back
to follow the lives of newer characters, such as Randall's foster child, Deja. As adults, Kate lives in Los Angeles, Randall and his family are in New Jersey,
and Kevin relocates from Los Angeles to New York City.
</item 9>

<item 10>
Anthony Bourdain: Parts Unknown
Anthony Bourdain: Parts Unknown is an American travel and food show on CNN which premiered on April 14, 2013. In the show, Anthony Bourdain travels the world
uncovering lesser-known places and exploring their cultures and cuisine. The show won ten Primetime Emmy Awards out of 31 nominations, as well as a 2013 Peabody
Award. The digital series Explore Parts Unknown, an editorial partnership with Roads & Kingdoms, won a Primetime Emmy Award for Outstanding Short Form
Nonfiction or Reality Series. Parts Unknown aired the last collection of episodes on CNN in the autumn of 2018. The series finale, titled "Lower East Side" —
bringing Bourdain's culinary travelogue full circle back to Bourdain's hometown of New York — aired November 11, 2018.
</item 10>

<item 11>
In Real Life (band)
The 10 - episode season began with 30 young male vocalists competing to become a member of the new five - piece boy band. Each week, the boys would rotate into
different groups and perform, at the end, the ``architects ''would put either two or three boys up for elimination and through live voting, a boy would be saved
by America. At the end of the season, the final five remaining boys would form the boy band and receive a recording contract with Hollywood Records After a 24 -
hour voting period the week before, it was announced at the final live show on August 24, 2017 that Tutton, Perez, Ramos, Calderon, and Conor were the winning
members and formed In Real Life. There, they premiered their debut single,`` Eyes Closed''. In Real Life performed live on Total Request Live in November 2017,
Good Morning America in December 2017, on Live with Kelly and Ryan and Jimmy Kimmel Live in February 2018, and performed ``How Badly ''on Despierta América in
April 2018. In 2018, the band released the singles`` Tattoo (How 'Bout You)'' and ``How Badly ''.
</item 11>

<item 12>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 12>

<item 13>
Ready Player One
Ready Player One is a 2011 LitRPG science fiction novel, and the debut novel of American author Ernest Cline. The story, set in a dystopian 2040s, follows
protagonist Wade Watts on his search for an Easter egg in a worldwide virtual reality game, the discovery of which will lead him to inherit the game creator's
fortune. Cline sold the rights to publish the novel in June 2010, in a bidding war to the Crown Publishing Group (a division of Random House). The book was
published on August 16, 2011. An audiobook was released the same day; it was narrated by Wil Wheaton, who was mentioned briefly in one of the chapters. In 2012,
the book received an Alex Award from the Young Adult Library Services Association division of the American Library Association and won the 2012 Prometheus
Award.
</item 13>

<item 14>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 14>

<item 15>
@Seven
At Seven, commonly stylised as @Seven, was a New Zealand comedy show where Petra Bagust and other comedians present the "real news" from the last 24 hours from
New Zealand and the rest of the world. The show replaced "Campbell Live", a New Zealand current-affairs program for the Summer Holidays in 2009/2010 whilst
"Campbell Live" took a break. "@Seven" finished for the 2009/2010 summer holiday break on 22 January 2010 and was replaced with the normal TV3 7pm show,
"Campbell Live". "@Seven" did not return the following summer break instead TV3 screened re-runs of "Modern Family".
</item 15>

<item 16>
Cheaters
As of October 2016, Cheaters has started its seventeenth season. On June 2 2018 longtime Cheaters detective Detective Gomez posted on his YouTube page that they
will be filming new episodes of Cheaters and will begin to show new episodes in September 2018 after a long hiatus.
</item 16>

<item 17>
2018 U.S. Open (golf)
2018 U.S. Open Tournament information Dates June 14 -- 17, 2018 Location Shinnecock Hills, New York Course (s) Shinnecock Hills Golf Club Organized by USGA Tour
(s) PGA Tour European Tour Japan Golf Tour Statistics Par 70 Length 7,440 yards (6,800 m) Field 156 players, 67 after cut Cut 148 (+ 8) Prize fund $12,000,000
€10,244,150 Winner's share $2,160,000 €1,843,947 Champion Brooks Koepka 281 (+ 1) ← 2017 2019 →
</item 17>

<item 18>
2018 NFL season
The 2018 NFL season will be the 99th season of the National Football League (NFL). The season is set begin on September 6, 2018 with the NFL Kickoff Game,
likely to be hosted by the defending Super Bowl LII champion. The season will conclude with Super Bowl LIII, the league's championship game, on February 3, 2019
at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 18>

<item 19>
Normal (New Girl)
After ``Normal ''aired, internet sources began to summarize the rules for True American, which the characters described as a mix of a drinking game and Candy
Land where the floor is lava; it also involves shouting the names of American presidents. The idea of True American came from a New Girl writer who played a
similar game in college. As she could not remember the game's exact rules, the writers focused on making the game as funny on the page as possible, but only
established chanting`` JFK! FDR!'' and walking on chairs. As the cast did not understand the game during shooting, the writers created more rules on the spot,
advised the actors to ``have fun, dig in, jump in ''and play it as if`` they'd been playing this thing for years and years and years.'' The high - energy feel
of the game and the amounts of coverage made filming True American more challenging for the actors than normal episodes. Producers Dave Finkel, Brett Baer, and
writer Luvh Rakhe, came up with most of the obscure American history facts, but much was cut from the finished episode.
</item 19>

<item 20>
Real Time with Bill Maher
Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01
- 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November
17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008
(2008 - 11 - 14) 7 31 February 20,
</item 20>

<item 21>
ABC World News Tonight
ABC World News Tonight (titled as ABC World News Tonight with David Muir for its weeknight broadcasts since September 2014 and simply ABC World News Tonight for
its weekend broadcasts) is the flagship daily evening television news program of ABC News, the news division of the American Broadcasting Company (ABC)
television network in the United States. Since 2014, the program's weekday broadcasts have been anchored by David Muir. Cecilia Vega and Tom Llamas rotated as
anchors of the Saturday editions and Sunday editions until Llamas was named sole weekend anchor in January 2017.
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
Dancing with the Stars (American season 24)
2017 1.8 6 11.18 2 (tied) N / A 1.95 N / A 13.15 6`` Week 6: Boy Bands vs. Girl Groups Night'' April 24, 2017 1.6 6 10.35 7 N / A N / A N / A N / A 7 ``Week 7:
A Night at the Movies Night ''May 1, 2017 1.6 6 10.31 8 (tied) N / A N / A N / A N / A 8`` Week 8: Quarterfinals'' May 8, 2017 1.5 6 9.95 10 (tied) N / A N / A
N / A N / A 9 ``Week 9: Semifinals ''May 15, 2017 1.5 5 10.07 7 (tied) N / A N / A N / A N / A 10`` Week 10: The Finals'' May 22, 2017 1.
</item 23>

<item 24>
Lost in Space (2018 TV series)
Lost in Space is an American science fiction television series based on a re-imagining of the 1965 series of the same name (itself a re-imagining of the 1812
novel The Swiss Family Robinson), following the adventures of a family of pioneering space colonists whose ship veers off - course. It is written by Matt Sazama
and Burk Sharpless and consists of ten episodes produced by Legendary Television, Synthesis Entertainment, Clickety - Clack Productions, and Applebox
Entertainment, with Zack Estrin serving as showrunner. Netflix released the series on April 13, 2018.
</item 24>

<item 25>
Celebrity Big Brother (American TV series)
The main television coverage of Celebrity Big Brother was screened on CBS during the winter of the 2017 -- 18 network television season. CBS decided to schedule
the spin - off during the February 2018 sweeps period to counterprogram NBC's coverage of the 2018 Winter Olympics. Episodes aired on Sundays, Mondays,
Wednesdays, and Fridays with two special episodes on Thursday, February 8 and Saturday, February 24. All episodes aired for one hour and aired from 8: 00 - 9:
00 p.m. EST; the Friday episodes and the season finale, however, ran for two hours each (from 8: 00 - 10: 00 p.m. EST). The live Internet feeds returned for the
American version of Celebrity Big Brother as part of CBS All Access. Alongside the weekly shows on CBS, the companion series Big Brother: After Dark returned on
Pop under the title Celebrity Big Brother: After Dark. The show provided live coverage nightly from inside the House.
</item 25>

<item 26>
2018 NFL season
The 2018 NFL season will be the 99th season of the National Football League (NFL). The season is set to begin on September 6, 2018 with the NFL Kickoff Game
with the defending Super Bowl LII champion Philadelphia Eagles hosting the Atlanta Falcons. The season will conclude with Super Bowl LIII, the league's
championship game, on February 3, 2019 at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 26>

<item 27>
America's Got Talent
During the live shows, a group of acts ranging from only a Top 20 (season two), to as many as 60, compete for viewers' and judges' votes. In the first season,
the judges could not end an act's performance, but could either ``check ''or`` X'' the performance during their critique. Since season two (2007), judges have
been able to end an act's performance early, and the ``check ''was removed. Generally, acts each perform first in a live round consisting of a series of
quarterfinals. In seasons with YouTube auditions, the round of live judging of YouTube finalists takes place then, as part of these quarterfinals. Then there
may be additional shows for`` Wild Card'' acts -- acts that one or more of the judges select to be given one more chance for audience vote despite previous
elimination. From these shows, the existing group is narrowed through votes by the public and / or the judges (depending on the season).
</item 27>

<item 28>
2018–19 NHL season
The 2018 -- 19 NHL season will be the 102nd season of operation (101st season of play) of the National Hockey League. 31 teams will be competing in an 82 - game
regular season. The regular season is scheduled to begin on October 3, 2018, and will end on April 6, 2019. The 2019 Stanley Cup playoffs will then begin a few
days afterwards, with the Stanley Cup Finals held in early June.
</item 28>

<item 29>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosted a game against the
Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played on February
18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14, 2018.
</item 29>

<item 30>
2018 Major League Baseball season
The 2018 Major League Baseball season began on March 29, 2018, and is scheduled to end on September 30. The Postseason will begin on October 2. The 2018 World
Series is set to begin on October 23, and a potential Game 7 is scheduled on October 31.
</item 30>

<item 31>
The Big Story (radio and TV series)
The Big Story is an American radio and television crime drama which dramatized the true stories of real-life newspaper reporters. The only continuing character
was the narrator, Bob Sloane.
</item 31>

<item 32>
Whose Line Is It Anyway? (American TV series)
Whose Line Is It Anyway? Genre Comedy Created by Dan Patterson Mark Leveson Presented by Drew Carey Aisha Tyler Starring Ryan Stiles Colin Mochrie Wayne Brady
Country of origin United States Original language (s) English No. of seasons 14 No. of episodes 314 (list of episodes) Production Running time 22 minutes
Production company (s) Hat Trick Productions Warner Bros. Television Angst Productions Warner Horizon Television Release Original network ABC (1998 -- 2004) ABC
Family (2005 -- 2007) The CW (2013 --) Picture format 4: 3 (ABC) HDTV 1080i (The CW) Original release August 5, 1998 (1998 - 08 - 05) -- present Chronology
Related shows Whose Line Is It Anyway? (UK TV series) External links Website
</item 32>

<item 33>
24: Legacy
Consisting of 12 episodes, the show follows the life of war hero Eric Carter (Corey Hawkins) using real time method of narration. Miranda Otto plays Rebecca
Ingram, the former head of the now revived Counter Terrorist Unit in Washington, D.C. Set three years after the events of 24: Live Another Day, it adheres to
the real time concept of covering the events of a 24 - hour period and begins and ends at 12: 00 p.m. However, like Live Another Day, there is a 12 - hour time
jump within the final episode.
</item 33>

<item 34>
Real Time with Bill Maher
2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 35 January 20, 2017 (2017
- 01 - 20) November 17, 2017 (2017 - 11 - 17) 16 TBA January 19, 2018 (2018 - 01 - 19) TBA
</item 34>

<item 35>
Lost in Space (2018 TV series)
Lost in Space is an American science fiction web television series based on a re-imagining of the 1965 series of the same name, following the adventures of a
family of pioneering space colonists whose spaceship veers off - course. It is written by Matt Sazama and Burk Sharpless and consists of 10 episodes. The series
is produced by Legendary Television, Synthesis Entertainment, Clickety - Clack Productions, and Applebox Entertainment, with Zack Estrin serving as showrunner.
The series was released on April 13, 2018, on Netflix.
</item 35>

<item 36>
RuPaul's Drag Race (season 6)
RuPaul's Drag Race Season 6 Broadcast from February 24 (2014 - 02 - 24) -- May 19, 2014 (2014 - 05 - 19) Judges RuPaul Michelle Visage Santino Rice Host (s)
RuPaul Broadcaster Logo Competitors 14 Winner Bianca Del Rio Origin New York, NY Runner - up Adore Delano Courtney Act Chronology ◀ Season 6 ▶
</item 36>

<item 37>
2017–18 NBA season
The 2017 -- 18 NBA season will be the 72nd season of the National Basketball Association (NBA). The regular season will begin on October 17, 2017, earlier than
previous seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosting a game
against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played
on February 18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14,
2018.
</item 37>

<item 38>
Big Brother (American TV series)
The series currently has two spin - offs: Big Brother: Over The Top, which was the first reality game show to air exclusively on a streaming platform airing in
Fall 2016 on CBS's streaming service, CBS All Access; and Celebrity Big Brother, set to air on CBS in early 2018.
</item 38>

<item 39>
America's Funniest Home Videos
In May 2017, ABC renewed AFV for a 28th season. For the start of the season on October 8, 2017 instead of leading off Sunday nights, it aired Sunday nights at 8
p.m. ET / 7 p.m. CT and was lead into at the start of the season by The Toy Box. During some parts of the holiday season starting on November 26, 2017 and
remaining that way for almost the first two months of 2018 through January 21, 2018 (and final 'repeat / repeat' on February 4, 2018), AFV aired in a 'repeat /
new episode' scheduling format. AFV returned with new episodes in the 7 / 6 central timeslot (still an hour - long on Sunday nights) due to holiday movie
presentations and specials airing on ABC on Sunday nights at 8 / 7 central during the holiday season on December 10, 2017 and then permanently starting on
February 11, 2018. ABC renewed AFV for a 29th season on March 13, 2018.
</item 39>

<item 40>
Amy Farrington
Amy Farrington (born September 20, 1966) is an American actress and model that is best known for her role as Stacey Devers on "The Michael Richards Show". She
was born in Boston, Massachusetts but raised in Garland, a suburb of Dallas, Texas. After attending a musical theatre conservatory program, she worked in local
and regional theatres before moving to Chicago. In Chicago, she performed at several theaters including The Bailwick Repertory, The Court Theatre and the
Steppenwolf Theatre. Twenty plays later, she moved to Los Angeles. Her first job was as a series regular in a pilot for NBC, followed by the series, "The
Michael Richards Show" (2000), for the same network. She then went on to star in pilots for several networks and guest-starred and recurred on numerous sitcoms
including "Will & Grace" (1998), "Just Shoot Me!" (1997), "Malcolm in the Middle" (2000), "Two and a Half Men" (2003), "The King of Queens" (1998) and "The New
Adventures of Old Christine" (2006). Young Sheldon (2018).
</item 40>

<item 41>
The Swift Show
The Swift Show is an American variety/game show that aired on Thursdays at 8:30pm EST on NBC premiering April 1, 1948 and running to 1949.
</item 41>

<item 42>
Extreme Rules (2018)
The card consisted of twelve matches, including two on the pre-show. In the main event, Dolph Ziggler retained the Intercontinental Championship by defeating
Seth Rollins 5 -- 4 in an Iron Man match that went into sudden death overtime. This was the first time that an Intercontinental Championship match was the main
event of a WWE pay - per - view since Backlash in 2001. In the penultimate match, AJ Styles retained the WWE Championship against Rusev. On the undercard, Alexa
Bliss retained the Raw Women's Championship against Nia Jax in an Extreme Rules match, Bobby Lashley defeated Roman Reigns, and Shinsuke Nakamura defeated Jeff
Hardy for the United States Championship.
</item 42>

<item 43>
Ex on the Beach (British series 8)
The eighth series of Ex on the Beach, a British television programme is expected to begin on 20 March 2018. The series was confirmed in August 2017. The cast
members for this series were confirmed on 20 February 2018, and includes Geordie Shore star Marnie Simpson as well as The X Factor contestant, and Stereo Kicks
and Union J singer Casey Johnson.
</item 43>

<item 44>
CNBC Tonight
CNBC Tonight is a weeknight business news programme broadcast live from 1800 - 2000 HK/SG/TWN time on CNBC Asia from 16 February 2005 to 16 December 2005. It
took the timeslot vacated by 3 former CNBC Asia programmes, "Business Center", "The Asian Wall Street Journal" and "e". The two-hour programme combined the mix
of Asian and global news headlines, corporate news and personal finance. It also featured upscale lifestyle features on travel, health, food and leisure. CNBC
Tonight was co-hosted by May Lee and Teymoor Nabili.
</item 44>

<item 45>
When Love Comes to Town (TV series)
When Love Comes to Town is an Australian dating reality television series that first aired on the Nine Network on 20 May 2014. The series is hosted by Natalie
Gruzlewski, who previously also hosted a similar series The Farmer Wants a Wife.
</item 45>

<item 46>
Real Time with Bill Maher
2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 TBA January 20, 2017
(2017 - 01 - 20) TBA
</item 46>

<item 47>
Real Time with Bill Maher
2009 (2009 - 02 - 20) October 16, 2009 (2009 - 10 - 16) 8 25 February 19, 2010 (2010 - 02 - 19) November 12, 2010 (2010 - 11 - 12) 9 35 January 14, 2011 (2011 -
01 - 14) November 11, 2011 (2011 - 11 - 11) 10 35 January 13, 2012 (2012 - 01 - 13) November 16, 2012 (2012 - 11 - 16) 11 35 January 18, 2013 (2013 - 01 - 18)
November 22, 2013 (2013 - 11 - 22) 12 35 January 17, 2014 (2014 - 01 - 17) November 21, 2014 (2014 - 11 - 21) 13 35 January 9, 2015 (2015 - 01 - 09) November
20,
</item 47>

<item 48>
Ex on the Beach (British series 7)
The seventh series of Ex on the Beach, a British television programme is expected to begin on 20 June 2017 on MTV. The series was confirmed on 26 February 2017.
The group of cast for this series include Geordie Shore stars Chloe Ferry and Marty McKenna, Love Island contestants Max Morley and Josh Ritchie, as well as
Beauty School Cop Outs cast member Savannah Kemplay. Star of series five David Hawley also featured in this series. Marty and Josh had also previously appeared
in the third and sixth series of the show respectively.
</item 48>

<item 49>
Ex on the Beach (American TV series)
Ex on the Beach Genre Reality game show Presented by Romeo Miller Country of origin United States Original language (s) English No. of seasons No. of episodes
10 Production Location (s) Hilo, Hawaii Release Original network MTV Original release April 19, 2018 (2018 - 04 - 19) -- present Chronology Related shows Are
You the One? The Bachelor The Bachelorette Bad Girls Club Big Brother The Challenge Vanderpump Rules External links Website
</item 49>

<item 50>
Westworld (TV series)
Nolan and Joy serve as executive producers, along with J.J. Abrams, Jerry Weintraub, and Bryan Burk. The first season was broadcast between October 2 and
December 4, 2016; it comprised ten episodes. In November 2016, HBO renewed the series for a ten - episode second season, which was broadcast from April 22 to
June 24, 2018. Westworld's debut on HBO had the network's highest viewership ratings for a premiere since the first episode of True Detective in 2014. Moreover,
the series ranks as the most - watched first season of any HBO original series. On May 1, 2018, Westworld was renewed for a third season.
</item 50>

<item 51>
Congress of the New Right
The Congress of the New Right (, Nowa Prawica or just KNP) is an economically libertarian, socially conservative and Eurosceptic political party in Poland. The
party was founded on 25 March 2011 by Janusz Korwin-Mikke, from the merger of the Liberty and Lawfulness (WiP) with several members of the Real Politics Union
(UPR). The former leader Korwin-Mikke was ousted from the party in 2015. The party assumed the official name Congress of the New Right on 12 May 2011.
</item 51>

<item 52>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 52>

<item 53>
Dancing with the Stars (American season 24)
2017 1.8 7 10.54 5 (tied) N / A N / A N / A N / A 11 ``Week 10: Season Finale ''May 23, 2017 1.4 5 8.91 7 N / A N / A N / A N / A
</item 53>

<item 54>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018.
</item 54>

<item 55>
The Race Race
The Race Race was a 2008 radio show on Australia-wide radio station Triple J by Australian comedian team The Chaser. It was hosted by Chaser members Craig
Reucassel and Chris Taylor, with guest appearances from fellow Chaser member Chas Licciardello. The show directly commented on the 2008 United States
presidential election.
</item 55>

<item 56>
Who Wants to Be a Millionaire (American game show)
The original U.S. version aired on ABC from August 16, 1999 to June 27, 2002, and was hosted by Regis Philbin. The daily syndicated version of the show began
airing on September 16, 2002, and was hosted for eleven seasons by Meredith Vieira until May 31, 2013. Later hosts included Cedric the Entertainer in the 2013
-- 14 season, Terry Crews in the following season (2014 -- 15), and Chris Harrison, who began hosting on September 14, 2015.
</item 56>

<item 57>
The Gossip Game
The Gossip Game is an American reality television series on VH1 that debuted on April 1, 2013, and chronicles the lives of seven media personalities who cover
the urban entertainment market and reside in New York City. Cast member Vivian Billings confirmed via her blog in June 2013 that the series will not be
returning for a second season.
</item 57>

<item 58>
Life of Ryan
Life of Ryan is an American reality television series on MTV. The series debuted on August 27, 2007 with the second season premiering on January 8, 2008. The
series follows the day-to-day life of professional skateboarder Ryan Sheckler as he manages his personal life and his career. Most episodes take place at
Sheckler's home in San Clemente, California. His friends, along with fellow professional skateboarders, make various appearances in the series. The show aired
for 3 seasons total.
</item 58>

<item 59>
2017–18 NBA season
The 2017 -- 18 NBA season was the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018 and ends on June 17, 2018
</item 59>

<item 60>
The Breakfast Club (radio show)
The Breakfast Club is an American syndicated radio show based in New York City hosted by DJ Envy, Angela Yee and Charlamagne tha God. It currently airs in 50
plus markets around the country and on REVOLT every morning. Common topics of discussion on the show are celebrity gossip (especially in the hip hop industry),
progressive politics, sexual and dating issues.
</item 60>

<item 61>
Basketball Wives LA
The sixth season of ``Basketball Wives LA ''was confirmed by VH1 with a premiere date of April 17, 2017. Filming started in October 2016 and Evelyn Lozada a
former cast member of Basketball Wives has confirmed her return on social media and via The Real where she severed as a guest host for a week. Jennifer Williams
also a former cast member of Basketball Wives has been spotted filming with cast member Tami Roman. Also this season four newbies Aja Metoyer, Keonna Green,
Bonnie - Jill Laflil, and Evelyn Lozada taking on the main cast replacing departing cast members Angel Brinks, LaTosha Duffey, Angel Love.
</item 61>

<item 62>
Nexo Knights
A 5th season of Nexo knights is set to release on June 21st, 2018. Monstrux will become a digital virus with the sole purpose of infecting Merlock and taking
over the kingdom.
</item 62>

<item 63>
Jenny Slate
Jenny Sarah Slate (born March 25, 1982) is an American comedian, actress, voice actress and author, best known for her role as Donna Stern in Obvious Child, as
well as being the co-creator of the Marcel the Shell with Shoes On short films and children's book series. She is also known for being a cast member on Saturday
Night Live for the 2009 / 10 season and for her appearances in shows such as House of Lies, Married, Parks and Recreation, Bob's Burgers, Hello Ladies, Kroll
Show, and Girls.
</item 63>

<item 64>
Meet the Press
The program has been hosted by 12 different moderators to date, beginning with creator Martha Rountree. The show's moderator since 2014 is Chuck Todd, who also
serves as political director for NBC News.
</item 64>

<item 65>
The New New Rules
The New New Rules: A Funny Look At How Everybody But Me Has Their Head Up Their Ass is a book by Bill Maher. It is the sequel to his 2005 book, "". The book was
published in late 2011 by Blue Rider Press, an imprint of Penguin Books.
</item 65>

<item 66>
Alive and Schticking
"Alive and Schticking" is the season premiere of the American television series "Will & Grace"s eighth season. It was written by Bill Wrubel and directed by
series producer James Burrows. The episode was broadcast live on NBC in the United States on September 29, 2005, and was performed twice by the actors that
evening for the East and West coasts. Alec Baldwin guest starred in "Alive and Schticking" and received an Emmy Award nomination for his performance.
</item 66>

<item 67>
Ex on the Beach (British series 9)
The ninth series of Ex on the Beach, a British television programme began on 15 August 2018, The series was confirmed at the end of the eighth series final
episode in May 2018. The cast members for this series were confirmed on 23 July 2018, and features former Made in Chelsea cast member Daisy Robins, as well as
The Valleys star Natalee Harris. The series was filmed in Tulum, Mexico at the luxury villa Playaakun. This series it was revealed that the exes would have more
power than ever before, as the ``Tablet of Terror ''continued to throw twists at them.
</item 67>

<item 68>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom in season 3, Girlfriends' Guide to Bossing Up in season 4, and Girlfriends' Guide to
Ever After in season 5) is an American comedy-drama television series developed by Marti Noxon for the American cable network Bravo. Based on the "Girlfriends'
Guides" book series by Vicki Iovine, the series revolves around Abby McCarthy, a self-help author who finds solace in new friends and adventures as she faces an
impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett and Necar Zadegan co-star. Janeane Garofalo was part of the main cast for the
first seven episodes of season 1 before departing the cast. She was replaced in episode 8 with Alanna Ubach. Paul Adelstein co-starred as a main cast member for
the first two seasons, before being reduced to a recurring character for the third and fifth seasons. Retta recurred during the show's second season before
being promoted to the main cast at the start of season 3.
</item 68>

<item 69>
The New Day (professional wrestling)
The stable originally debuted on the July 21, 2014 episode of Raw, but made their official television debut as The New Day in November 2014. On April 2015 at
Extreme Rules, they won their first WWE Tag Team Championship. They lost the championship to The Prime Time Players the following month at Money in the Bank,
but won it back in August at SummerSlam; their second reign became the longest in the title's history, the first to last more than a year, and the last with the
title being the sole tag team championship in WWE. On December 14, 2016, they became the longest reigning tag team champions in WWE history (beating
Demolition's 28 - year - old record of 478 days with WWE's original World Tag Team Championship) and the longest reigning champions for any WWE championship
over the last two decades; they lost the renamed Raw Tag Team Championship four days later to Cesaro and Sheamus. After being drafted to SmackDown in April
2017, they went on to capture the SmackDown Tag Team Championship on two separate occasions.
</item 69>

<item 70>
2018 NFL season
The 2018 NFL season will be the 99th season of the National Football League (NFL). The season is set to begin on September 6, 2018 with the NFL Kickoff Game, to
be hosted by the defending Super Bowl LII champion Philadelphia Eagles. The season will conclude with Super Bowl LIII, the league's championship game, on
February 3, 2019 at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 70>

<item 71>
Normal (New Girl)
Fox subsequently released a set of official rules for the game, which can be summarized ``There are no real rules ''. The characters also played True American
in`` Cooler'', the 15th episode of the second season, in ``Mars Landing '', the 20th episode of the third season and in`` Wedding Eve'' the 21st episode of the
fifth season.
</item 71>

<item 72>
America's Got Talent
During seasons one through six (2006 -- 11), the live shows were filmed at Stage 36 of CBS Television City in Los Angeles. In season seven (2012), the live
shows were held at the New Jersey Performing Arts Center in Newark. From seasons eight through ten (2013 -- 15), live performances were held at Radio City Music
Hall in New York. From season eleven (2016) onwards the live shows are being held at the Dolby Theatre.
</item 72>

<item 73>
This Is Your Life
This Is Your Life was an American reality documentary series broadcast on NBC radio from 1948 to 1952, and on NBC television from 1952 to 1961. It was
originally hosted by its creator and producer Ralph Edwards. In the program, the host would surprise guests and then take them through a retrospective of their
lives in front of an audience, including appearances by colleagues, friends, and family. Edwards revived the show in 1971 -- 1972, and Joseph Campanella hosted
a version in 1983. Edwards returned for some specials in the late 1980s, before his death in 2005.
</item 73>

<item 74>
WRNJ
WRNJ (1510 AM) is a radio station in Hackettstown, New Jersey broadcasting an adult contemporary format. The station is owned locally by WRNJ Radio, Inc. and
features programing from ABC News Radio.
</item 74>

<item 75>
Real Time with Bill Maher
Real Time with Bill Maher is a talk show that airs weekly on HBO, hosted by comedian and political satirist Bill Maher. Much like his previous series
"Politically Incorrect" on Comedy Central and later ABC, "Real Time" features a panel of guests who discuss current events in politics and the media. Unlike the
previous show, guests are usually better versed in the subject matter: more experts such as journalists, professors, and politicians participate in the panel,
and fewer actors and celebrities are included.
</item 75>

<item 76>
The Biggest Loser (season 2)
The Biggest Loser (season 2) is the second season of the NBC competitive reality television series entitled "The Biggest Loser". The second season premiered on
September 13, 2005, and like season one features overweight contestants who compete by trying to lose the most weight. The show is hosted by comedian Caroline
Rhea, with Bob Harper and Jillian Michaels joining as the
</item 76>

<item 77>
Murphy Brown
In the show's 1991 -- 92 season, Murphy became pregnant. When her baby's father (ex-husband and current underground radical Jake Lowenstein) expressed his
unwillingness to give up his own lifestyle to be a parent, Murphy chose to have the child and raise it alone. Another major fiction - reality blending came at
Murphy's baby shower: the invited guests were journalists Katie Couric, Joan Lunden, Paula Zahn, Mary Alice Williams and Faith Daniels, who treated the
fictional Murphy and Corky as friends and peers.
</item 77>

<item 78>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Top seed Houston Rockets Top scorer James Harden (Houston) Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 78>

<item 79>
Chasing News
Chasing News with Bill Spadea (formerly Chasing New Jersey and Chasing News) is a news and talk show program broadcast by WWOR-TV, a MyNetworkTV O&O based in
Secaucus, New Jersey and serving New York City, and sister to Fox flagship station WNYW-TV. The program airs nightly at 11 PM on WWOR and is rerun on WNYW and
its sister station, WTXF-TV.
</item 79>

<item 80>
The Rachel Maddow Show
The Rachel Maddow Show (also abbreviated TRMS) is a daily news and opinion television program that airs on MSNBC, running in the 9:00 pm ET timeslot Monday
through Friday. It is hosted by Rachel Maddow, who gained a public profile via her frequent appearances as a progressive pundit on programs aired by MSNBC. It
is based on her former radio show of the same name. The show debuted on September 8, 2008.
</item 80>

<item 81>
2018 NFL season
The 2018 NFL season is the 99th season of the National Football League (NFL). The season began on September 6, 2018 with the NFL Kickoff Game with the defending
Super Bowl LII champion Philadelphia Eagles defeating the Atlanta Falcons 18 -- 12. The season will conclude with Super Bowl LIII, the league's championship
game, on February 3, 2019 at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 81>

<item 82>
Taylor Armstrong
Taylor Armstrong Armstrong at the 2012 GQ Men of the Year Awards Shana Lynette Hughes (1971 - 06 - 10) June 10, 1971 (age 46) Independence, Kansas, United
States Residence Beverly Hills, California, United States Other names Shana Taylor, Shana Ford, Taylor Ford Occupation Television personality, philanthropist
Years active 2010 -- present Known for The Real Housewives of Beverly Hills Spouse (s) Russell Armstrong (2005 -- 2011; his death) John Bluher (2014 -- present)
Children
</item 82>

<item 83>
Len Turner
Len Turner is a former news anchor and reporter who appeared regularly on American local television stations from 1990-2008. From 2006-2008, he was an anchor
and a reporter for News 12 New Jersey, a 24-hour all news channel in the New York City metropolitan area. From 2005-2006, he was a reporter for WTXF, the Fox
Broadcasting station in Philadelphia. In 2005, he received an Emmy Award for coverage of spot news from the National Academy of Television Arts and Sciences. He
also has appeared on the following U.S. television stations: KTVI, St. Louis, WPTV-TV West Palm Beach, Florida, WEAR-TV Pensacola, Florida and WUFT-TV
Gainesville, Florida. His work has appeared on the following national networks: CNN, CNN Headline News, CNN.com, The Weather Channel, Fox News Channel, MSNBC.
His work has appeared on local broadcast stations via these feed services: CNN Newsource, NBC NewsChannel, ABC NewsOne, and Fox News Edge.
</item 83>

<item 84>
2030 (novel)
2030: The Real Story of What Happens to America is the first novel by American actor and comedian Albert Brooks.
</item 84>

<item 85>
New York Giants Radio Network
The New York Giants Radio Network is a broadcast radio network based in New York City, the official radio broadcaster of the New York Giants. The network's
radio broadcasts are currently flagshipped at WFAN, a station owned by CBS Radio. Overflow radio casts air on WCBS, WFAN's corporate sibling
</item 85>

<item 86>
Jersey Shore (TV series)
Jersey Shore is an American reality television series which ran on MTV from December 3, 2009 to December 20, 2012 in the United States. The series follows the
lives of eight housemates spending their summer at the Jersey Shore in the U.S. state of New Jersey. Season 2 followed the cast escaping the cold northeast
winter to Miami Beach, Florida, with Season 3 returning to the Jersey Shore. The fourth season, filmed in Italy, premiered on August 4, 2011. The show returned
for a fifth season, at Seaside Heights, New Jersey on January 5, 2012. The fifth - season finale aired on March 15, 2012. On March 19, 2012, MTV confirmed that
the series would return for their sixth season. On August 30, 2012, MTV announced that the Jersey Shore would end after the sixth season, which premiered on
October 4. The series finale aired on December 20, 2012.
</item 86>

<item 87>
The Challenge (TV series)
Later on, however, the series began using hosts: Eric Nies and Mark Long co-hosted a season, and Jonny Moseley and Dave Mirra hosted various seasons before T.J.
Lavin became the show's regular host by the 11th season.
</item 87>

<item 88>
Big Brother Naija (season 3)
Big Brother Naija 2018, also known as Big Brother Naija: Double Wahala is the third season of the Nigerian version of the reality show Big Brother. It was
launched on 28 January 2018 on DStv channel 198. Ex-housemate Ebuka Obi - Uchendu from season one as the host.
</item 88>

<item 89>
Winners & Losers
Winners & Losers is an Australian television drama series first broadcast on the Seven Network on 22 March 2011. It was created by the producers of "Packed to
the Rafters" and is aired in the show's former time slot. "Winners & Losers" focuses on the lives of four women living in Melbourne, after they win a large
amount of money in the Oz Lotto. Seven renewed "Winners & Losers" for a second season in July 2011 and it began airing from 26 June 2012. Two months later, it
was announced the series had been renewed for a third season. A fourth season was confirmed on 19 December 2013. A fifth season was confirmed on 3 December
2014.
</item 89>

<item 90>
Mobil 1 The Grid
Mobil 1 The Grid is a motorsport magazine show, which airs on Channel 4 in the United Kingdom on Saturday mornings (the first six episodes were shown on Friday
nights), and is repeated during the following week on Motors TV. It is also broadcast on CBS Sports Network in North America, and Fox Sports 3 in Latin America.
The show is narrated by Eddy Temple-Morris and Charlie Brougham, and supported by lubricant Mobil 1. It is produced by Sunset + Vine. The show first aired in
March 2009, and there were 26 weekly shows during the first year. In 2013, this increased to 30 episodes supported, by a new website which hosts exclusive
online features.
</item 90>

<item 91>
The Biggest Loser (season 16)
The Biggest Loser: Glory Days is the sixteenth season of The Biggest Loser which premiered on September 11, 2014 on NBC. Bob Harper and Dolvett Quince returned
as trainers, while Jillian Michaels decided to leave the show. There are two new trainers this season: Jessie Pavelka and Jennifer Widerstrom. This season, the
contestants are all former athletes including former National Football League players and Olympic Gold medalists. The contestants competed to win a $250,000
prize which was awarded to Toma Dobrosavljevic, the contestant with the highest percentage of weight loss.
</item 91>

<item 92>
The Biggest Loser (season 1)
The Biggest Loser (season 1) is the first season of the NBC reality television series entitled "The Biggest Loser", which premiered on October 19, 2004. The
show features overweight contestants competing to lose the largest percentage of their body weight and receive the title of 'Biggest Loser,' along with a
$250,000 grand prize. The first season featured twelve contestants divided into two teams of six players. The teams were each led by a personal trainer, Bob
Harper with the Blue Team and Jillian Michaels with the Red Team. The first season was hosted by Caroline Rhea.
</item 92>

<item 93>
The Franchise (TV series)
The Franchise is an American reality-documentary television show that debuted on July 13, 2011, on the Showtime television network. The series follows Major
League Baseball (MLB) teams before and during the baseball season.
</item 93>

<item 94>
2018 United States elections
2018 elections in the United States will be held on Tuesday, November 6, 2018, except for certain special elections. All these races, regardless if it is for a
federal, state, or local office, are being administered by the individual state and local governments instead of at the national or federal level. These midterm
elections will take place in the middle of Republican President Donald Trump's first term. All 435 seats in the United States House of Representatives and 35 of
the 100 seats in the United States Senate will be contested. In addition, 39 state and territorial governorships as well as numerous other state and local
elections will also be contested.
</item 94>

<item 95>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom starting with season 3) is an American comedy - drama television series developed by
Marti Noxon for the American cable network Bravo. Based on the Girlfriends' Guides book series by Vicki Iovine, the series revolves around Abby McCarthy, a self
- help author who finds solace in new friends and adventures as she faces an impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett,
Necar Zadegan and Paul Adelstein co-star. Janeane Garofalo was part of the main cast for the first seven episodes of season 1 before departing the cast. She was
replaced in episode 8 with Alanna Ubach. Retta recurred during the show's second season before being promoted to the main cast at the start of season 3.
</item 95>

<item 96>
New York, I Love You XOXO
Gossip Girl follows the lives of a group of young adults coming from a wealthy background. In this final episode, the death of Bart Bass rushes Chuck Bass (Ed
Westwick) to marry Blair Waldorf (Leighton Meester) and the identity of Gossip Girl is revealed. A five - year flash forward takes place and shows the wedding
of Dan Humphrey (Penn Badgley) to Serena van der Woodsen (Blake Lively).
</item 96>

<item 97>
Nothing Trivial
Nothing Trivial is a New Zealand comedy-drama television series, produced by South Pacific Pictures. The series is created by the duo of Gavin Strawhan and the
co-creator of "Outrageous Fortune", Rachel Lang. The pair, who also created the shows "Go Girls" and "This Is Not My Life", both write and executive produce the
show.
</item 97>

<item 98>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 98>
=== END ITEM id=cdef5509f44e3865 ===
