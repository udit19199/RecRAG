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

=== ITEM id=3282e468b161040b ===
Gold sentences and facts:
Sentence 0: Pizza Man is a 1991 comedy film starring Bill Maher and Annabelle Gurwitch; written and directed by J.F. Lawton who was credited in the film as J.D. Athens. The film received a PG-13 rating by the MPAA.
  Fact 0.0: Pizza Man is a 1991 comedy film.
  Fact 0.1: Pizza Man stars Bill Maher.
  Fact 0.2: Pizza Man stars Annabelle Gurwitch.
  Fact 0.3: Pizza Man was written by J.F. Lawton.
  Fact 0.4: Pizza Man was directed by J.F. Lawton.
  Fact 0.5: J.F. Lawton was credited in the film as J.D. Athens.
  Fact 0.6: Pizza Man received a PG-13 rating by the MPAA.
Sentence 1: Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01 - 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November 17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008 (2008 - 11 - 14) 7 31 February 20, 2009 (2009 - 02 - 20) October 16, 2009 (2009 - 10 - 16) 8 25 February 19, 2010 (2010 - 02 - 19) November 12, 2010 (2010 - 11 - 12) 9 35 January 14, 2011 (2011 - 01 - 14) November 11, 2011 (2011 - 11 - 11) 10 35 January 13, 2012 (2012 - 01 - 13) November 16, 2012 (2012 - 11 - 16) 11 35 January 18, 2013 (2013 - 01 - 18) November 22, 2013 (2013 - 11 - 22) 12 35 January 17, 2014 (2014 - 01 - 17) November 21, 2014 (2014 - 11 - 21) 13 35 January 9, 2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 35 January 20, 2017 (2017 - 01 - 20) November 17, 2017 (2017 - 11 - 17) 16 TBA January 19, 2018 (2018 - 01 - 19) TBA
  Fact 1.0: Season 1 had 20 episodes, first aired February 21, 2003 and last aired September 26, 2003.
  Fact 1.1: Season 2 had 23 episodes, first aired January 16, 2004 and last aired November 5, 2004.
  Fact 1.2: Season 3 had 23 episodes, first aired February 18, 2005 and last aired November 4, 2005.
  Fact 1.3: Season 4 had 24 episodes, first aired February 17, 2006 and last aired November 17, 2006.
  Fact 1.4: Season 5 had 24 episodes, first aired February 16, 2007 and last aired November 2, 2007.
  Fact 1.5: Season 6 had 27 episodes, first aired January 11, 2008 and last aired November 14, 2008.
  Fact 1.6: Season 7 had 31 episodes, first aired February 20, 2009 and last aired October 16, 2009.
  Fact 1.7: Season 8 had 25 episodes, first aired February 19, 2010 and last aired November 12, 2010.
  Fact 1.8: Season 9 had 35 episodes, first aired January 14, 2011 and last aired November 11, 2011.
  Fact 1.9: Season 10 had 35 episodes, first aired January 13, 2012 and last aired November 16, 2012.
  Fact 1.10: Season 11 had 35 episodes, first aired January 18, 2013 and last aired November 22, 2013.
  Fact 1.11: Season 12 had 35 episodes, first aired January 17, 2014 and last aired November 21, 2014.
  Fact 1.12: Season 13 had 35 episodes, first aired January 9, 2015 and last aired November 20, 2015.
  Fact 1.13: Season 14 had 38 episodes, first aired January 15, 2016 and last aired November 11, 2016.
  Fact 1.14: Season 15 had 35 episodes, first aired January 20, 2017 and last aired November 17, 2017.
  Fact 1.15: Season 16 has episodes listed as TBA, first aired January 19, 2018, and its last airing is TBA.

Retrieved items:
<item 1>
Pizza Man
Pizza Man is a 1991 comedy film starring Bill Maher and Annabelle Gurwitch; written and directed by J.F. Lawton who was credited in the film as J.D. Athens. The
film received a PG-13 rating by the MPAA.
</item 1>

<item 2>
Life of Ryan
Life of Ryan is an American reality television series on MTV. The series debuted on August 27, 2007 with the second season premiering on January 8, 2008. The
series follows the day-to-day life of professional skateboarder Ryan Sheckler as he manages his personal life and his career. Most episodes take place at
Sheckler's home in San Clemente, California. His friends, along with fellow professional skateboarders, make various appearances in the series. The show aired
for 3 seasons total.
</item 2>

<item 3>
The Gossip Game
The Gossip Game is an American reality television series on VH1 that debuted on April 1, 2013, and chronicles the lives of seven media personalities who cover
the urban entertainment market and reside in New York City. Cast member Vivian Billings confirmed via her blog in June 2013 that the series will not be
returning for a second season.
</item 3>

<item 4>
The Franchise (TV series)
The Franchise is an American reality-documentary television show that debuted on July 13, 2011, on the Showtime television network. The series follows Major
League Baseball (MLB) teams before and during the baseball season.
</item 4>

<item 5>
Punk'd
Punk'd is an American hidden camera–practical joke reality television program that first aired on MTV in 2003. It was created by Ashton Kutcher and Jason
Goldberg, with Kutcher serving as producer and host. It bears a resemblance to both the classic hidden camera show "Candid Camera" and to "TV's Bloopers &
Practical Jokes", which also featured pranks on celebrities. Being "punk'd" referred to being the victim of such a prank. New episodes hosted by King Bach and
DeStorm Power aired on BET.
</item 5>

<item 6>
Amy Farrington
Amy Farrington (born September 20, 1966) is an American actress and model that is best known for her role as Stacey Devers on "The Michael Richards Show". She
was born in Boston, Massachusetts but raised in Garland, a suburb of Dallas, Texas. After attending a musical theatre conservatory program, she worked in local
and regional theatres before moving to Chicago. In Chicago, she performed at several theaters including The Bailwick Repertory, The Court Theatre and the
Steppenwolf Theatre. Twenty plays later, she moved to Los Angeles. Her first job was as a series regular in a pilot for NBC, followed by the series, "The
Michael Richards Show" (2000), for the same network. She then went on to star in pilots for several networks and guest-starred and recurred on numerous sitcoms
including "Will & Grace" (1998), "Just Shoot Me!" (1997), "Malcolm in the Middle" (2000), "Two and a Half Men" (2003), "The King of Queens" (1998) and "The New
Adventures of Old Christine" (2006). Young Sheldon (2018).
</item 6>

<item 7>
2018 Major League Baseball season
The 2018 Major League Baseball season began on March 29, 2018, and is scheduled to end on September 30. The Postseason will begin on October 2. The 2018 World
Series is set to begin on October 23, and a potential Game 7 is scheduled on October 31.
</item 7>

<item 8>
Real Time with Bill Maher
Real Time with Bill Maher is a talk show that airs weekly on HBO, hosted by comedian and political satirist Bill Maher. Much like his previous series
"Politically Incorrect" on Comedy Central and later ABC, "Real Time" features a panel of guests who discuss current events in politics and the media. Unlike the
previous show, guests are usually better versed in the subject matter: more experts such as journalists, professors, and politicians participate in the panel,
and fewer actors and celebrities are included.
</item 8>

<item 9>
Real Time with Bill Maher
Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01
- 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November
17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008
(2008 - 11 - 14) 7 31 February 20,
</item 9>

<item 10>
The Challenge (TV series)
Later on, however, the series began using hosts: Eric Nies and Mark Long co-hosted a season, and Jonny Moseley and Dave Mirra hosted various seasons before T.J.
Lavin became the show's regular host by the 11th season.
</item 10>

<item 11>
Hell's Kitchen (American season 2)
Season 2 of Hell's Kitchen was cast during November 2005, started on June 12, 2006 and concluded on August 14, 2006. The winner was Heather West. Her prize was
the position of executive chef at the Red Rock Resort Spa and Casino in Las Vegas with a salary of $250,000, where she worked as chef at the Terra Rossa
Restaurant.
</item 11>

<item 12>
Basketball Wives LA
The sixth season of ``Basketball Wives LA ''was confirmed by VH1 with a premiere date of April 17, 2017. Filming started in October 2016 and Evelyn Lozada a
former cast member of Basketball Wives has confirmed her return on social media and via The Real where she severed as a guest host for a week. Jennifer Williams
also a former cast member of Basketball Wives has been spotted filming with cast member Tami Roman. Also this season four newbies Aja Metoyer, Keonna Green,
Bonnie - Jill Laflil, and Evelyn Lozada taking on the main cast replacing departing cast members Angel Brinks, LaTosha Duffey, Angel Love.
</item 12>

<item 13>
Here and Now (1992 TV series)
Here and Now is an American television sitcom that aired on NBC from September 19, 1992 to January 2, 1993. The series starred Malcolm-Jamal Warner in the lead
role, who prior to this series co-starred in "The Cosby Show" which ended its run in April 1992. Bill Cosby served as one of the show's executive producers
along with Warner serving as executive consultant credited as M.J. Warner. The song "Tennessee" by Arrested Development was used as the show's theme song.
</item 13>

<item 14>
Better Call Saul (season 4)
The first and second seasons mainly took place in 2002, with season three advancing the storyline to 2003. The fourth season also takes place mainly in 2003,
with the last three episodes taking place in 2004. In season four, Jimmy (Bob Odenkirk) and Kim (Rhea Seehorn) struggle to cope with Chuck's (Michael McKean)
death. Howard Hamlin (Patrick Fabian) believes that his decision to force Chuck out of HHM led to Chuck's death, and suffers with depression and disengagement
from work. Mike (Jonathan Banks) performs security inspections at Madrigal, disregarding the fact that his consulting contract was supposed to be only a paper
transaction. Gus (Giancarlo Esposito) has his suspicions about Nacho (Michael Mando) after Hector's (Mark Margolis) stroke. Nacho becomes a mole for Gus inside
the Salamanca organization. Gus hires an engineer and construction crew to begin construction of the meth ``superlab ''under the industrial laundry. Lalo
Salamanca (Tony Dalton) arrives to begin running the family's drug business.
</item 14>

<item 15>
America's Funniest Home Videos
In May 2017, ABC renewed AFV for a 28th season. For the start of the season on October 8, 2017 instead of leading off Sunday nights, it aired Sunday nights at 8
p.m. ET / 7 p.m. CT and was lead into at the start of the season by The Toy Box. During some parts of the holiday season starting on November 26, 2017 and
remaining that way for almost the first two months of 2018 through January 21, 2018 (and final 'repeat / repeat' on February 4, 2018), AFV aired in a 'repeat /
new episode' scheduling format. AFV returned with new episodes in the 7 / 6 central timeslot (still an hour - long on Sunday nights) due to holiday movie
presentations and specials airing on ABC on Sunday nights at 8 / 7 central during the holiday season on December 10, 2017 and then permanently starting on
February 11, 2018. ABC renewed AFV for a 29th season on March 13, 2018.
</item 15>

<item 16>
Ex on the Beach (British series 8)
The eighth series of Ex on the Beach, a British television programme is expected to begin on 20 March 2018. The series was confirmed in August 2017. The cast
members for this series were confirmed on 20 February 2018, and includes Geordie Shore star Marnie Simpson as well as The X Factor contestant, and Stereo Kicks
and Union J singer Casey Johnson.
</item 16>

<item 17>
Real Time with Bill Maher
2009 (2009 - 02 - 20) October 16, 2009 (2009 - 10 - 16) 8 25 February 19, 2010 (2010 - 02 - 19) November 12, 2010 (2010 - 11 - 12) 9 35 January 14, 2011 (2011 -
01 - 14) November 11, 2011 (2011 - 11 - 11) 10 35 January 13, 2012 (2012 - 01 - 13) November 16, 2012 (2012 - 11 - 16) 11 35 January 18, 2013 (2013 - 01 - 18)
November 22, 2013 (2013 - 11 - 22) 12 35 January 17, 2014 (2014 - 01 - 17) November 21, 2014 (2014 - 11 - 21) 13 35 January 9, 2015 (2015 - 01 - 09) November
20,
</item 17>

<item 18>
Dancing with the Stars (American season 24)
Episode Air date Rating / Share (18 -- 49) Viewers (millions) 18 -- 49 rank (Weekly) DVR 18 -- 49 DVR Viewers (millions) Total 18 -- 49 Total Viewers ``Week 1:
Premiere ''March 20, 2017 2.1 7 12.09 6 (tied) N / A 2.18 N / A 14.27`` Week 2'' March 27, 2017 1.7 6 11.12 11 (tied) N / A N / A N / A N / A ``Week 3: Vegas
Night ''April 3, 2017 1.5 5 10.47 13 (tied) N / A N / A N / A N / A`` Week 4: Most Memorable Year Night'' April 10, 2017 1.6 6 10.31 6 (tied) N / A 1.85 N / A
12.16 5 ``Week 5: Disney Night ''April 17, 2017 1.
</item 18>

<item 19>
Family Guy (season 7)
Family Guy's seventh season first aired on the Fox network in sixteen episodes from September 28, 2008 to May 17, 2009 before being released as two DVD box sets
and syndicated. The animated television series follows the dysfunctional Griffin family (father Peter, mother Lois, daughter Meg, son Chris, baby Stewie and
their anthropomorphic dog Brian), who reside in the town of Quahog. The show features the voices of series creator Seth MacFarlane, Alex Borstein, Seth Green,
and Mila Kunis in the roles of the Griffin family. The executive producers for the seventh season were MacFarlane, Danny Smith, David Goodman and Chris
Sheridan. Goodman and Sheridan served as showrunners for season seven.
</item 19>

<item 20>
Gemini Division
Gemini Division is an American science fiction series of five- to seven-minute long episodes created by Electric Farm Entertainment which went into production
in March 2008. Based on an original story by Brent Friedman the online series was developed by Joshua Stern. The show currently airs on NBC.com as part of their
online content lineup. The series began August 18, 2008. The series stars Rosario Dawson, who worked with Electric Farm Entertainment on the Webby nominated
cult internet series "Afterworld". J Alex Reed and Duane Loose will be showrunners, while Brent Friedman and Stan Rowgow serve as executive producers. The
writing staff includes Brent Friedman, Andy Black, Lawrence Frank, and Jacqui Zambrano. Stan Rogow is also credited as Director and is presumed to direct a
number of the episodes with the rest being directed by Neal Israel. Web content development is being managed by producers Ben Raab and Deric Hugues web content
producers.
</item 20>

<item 21>
This Is Your Life
This Is Your Life was an American reality documentary series broadcast on NBC radio from 1948 to 1952, and on NBC television from 1952 to 1961. It was
originally hosted by its creator and producer Ralph Edwards. In the program, the host would surprise guests and then take them through a retrospective of their
lives in front of an audience, including appearances by colleagues, friends, and family. Edwards revived the show in 1971 -- 1972, and Joseph Campanella hosted
a version in 1983. Edwards returned for some specials in the late 1980s, before his death in 2005.
</item 21>

<item 22>
Pizza Hut
Pizza Hut is an American restaurant chain and international franchise founded in 1958 by Dan and Frank Carney. The company is known for its Italian - American
cuisine menu including pizza and pasta, as well as side dishes and desserts. Pizza Hut has over 16,000 locations worldwide as of 2015, and is a subsidiary of
Yum! Brands, Inc., one of the world's largest restaurant companies.
</item 22>

<item 23>
The Boy Nexxt Door
The Boy Nexxt Door is a reality television show currently airing on the Playboy TV network. It follows the real-life adventures of Danny Vegas, an amateur
filmmaker hoping to break into the adult video business. Episodes generally have a comedic tone and follow Danny's mission to shoot sexually-related content,
while living in his parents' basement and working full-time as a pizza delivery boy. Several real pornographic actors have had a guest role in the series,
including Lilly Thai, Evan Stone, and Tyla Wynn.
</item 23>

<item 24>
Jersey Shore (TV series)
Jersey Shore is an American reality television series which ran on MTV from December 3, 2009 to December 20, 2012 in the United States. The series follows the
lives of eight housemates spending their summer at the Jersey Shore in the U.S. state of New Jersey. Season 2 followed the cast escaping the cold northeast
winter to Miami Beach, Florida, with Season 3 returning to the Jersey Shore. The fourth season, filmed in Italy, premiered on August 4, 2011. The show returned
for a fifth season, at Seaside Heights, New Jersey on January 5, 2012. The fifth - season finale aired on March 15, 2012. On March 19, 2012, MTV confirmed that
the series would return for their sixth season. On August 30, 2012, MTV announced that the Jersey Shore would end after the sixth season, which premiered on
October 4. The series finale aired on December 20, 2012.
</item 24>

<item 25>
Jacoby Shaddix
Shaddix served as the host of the MTV show "Scarred" for the entirety of the show's cycle, presenting both seasons and all 20 episodes of the show, which
spanned from April 10 to September 18, 2007. Shaddix would ultimately leave the show due to touring demands with Papa Roach. The name of the show was based on
the Papa Roach song "Scars".
</item 25>

<item 26>
Ex on the Beach (American TV series)
Ex on the Beach Genre Reality game show Presented by Romeo Miller Country of origin United States Original language (s) English No. of seasons No. of episodes
10 Production Location (s) Hilo, Hawaii Release Original network MTV Original release April 19, 2018 (2018 - 04 - 19) -- present Chronology Related shows Are
You the One? The Bachelor The Bachelorette Bad Girls Club Big Brother The Challenge Vanderpump Rules External links Website
</item 26>

<item 27>
Saturday Night Live (season 5)
To keep the show going, Lorne Michaels upgraded many of the show's writers to featured cast member status: Peter Aykroyd (Dan's brother), Jim Downey, Brian
Doyle-Murray (Bill's brother), Don Novello, Tom Schiller and Alan Zweibel. Band leader Paul Shaffer also joined the cast, becoming the first person from the
"SNL" band to become a cast member. Harry Shearer joined the show as a featured cast member and was promoted to repertory status during the season.
</item 27>

<item 28>
The Real World: Cancun
The Real World: Cancun is the twenty-second season of MTV's reality television series "The Real World", which focuses on a group of diverse strangers living
together for several months in a different city each season, as cameras follow their lives and interpersonal relationships. It is the only season of "The Real
World" to be filmed in Mexico.
</item 28>

<item 29>
2017–18 NBA season
The 2017 -- 18 NBA season will be the 72nd season of the National Basketball Association (NBA). The regular season will begin on October 17, 2017, earlier than
previous seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosting a game
against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played
on February 18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14,
2018.
</item 29>

<item 30>
Jenny Slate
Jenny Sarah Slate (born March 25, 1982) is an American comedian, actress, voice actress and author, best known for her role as Donna Stern in Obvious Child, as
well as being the co-creator of the Marcel the Shell with Shoes On short films and children's book series. She is also known for being a cast member on Saturday
Night Live for the 2009 / 10 season and for her appearances in shows such as House of Lies, Married, Parks and Recreation, Bob's Burgers, Hello Ladies, Kroll
Show, and Girls.
</item 30>

<item 31>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosted a game against the
Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played on February
18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14, 2018.
</item 31>

<item 32>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018.
</item 32>

<item 33>
Cheaters
As of October 2016, Cheaters has started its seventeenth season. On June 2 2018 longtime Cheaters detective Detective Gomez posted on his YouTube page that they
will be filming new episodes of Cheaters and will begin to show new episodes in September 2018 after a long hiatus.
</item 33>

<item 34>
Pam Beesly
Season three marks a turning point for Pam's character: she gains self - confidence and appears less passive and more self - assured as the season progresses.
In ``Gay Witch Hunt, ''the season's opener, it is revealed that Pam got cold feet before her wedding and did not marry Roy after all, and that Jim transferred
to a different Dunder Mifflin branch, in Stamford, shortly after Pam rejected him a second time, after their kiss. Pam moves into her own apartment, begins
taking art classes, a pursuit that Roy had previously dismissed as a waste of time, and buys a new car, a blue Toyota Yaris. Jim returns to Scranton later on as
a result of`` The Merger'', and brings along a female co-worker, Karen Filippelli, whom he begins dating. Jim and Pam appeared to have ended all communication
after Jim transfers to the Stamford branch (aside from an episode in which Jim accidentally calls Pam at the end of the work day), and their episodes together
following the branch merge are tense, despite both admitting to still harboring feelings for the other during the presence of the documentary cameras.
</item 34>

<item 35>
RuPaul's Drag Race (season 6)
RuPaul's Drag Race Season 6 Broadcast from February 24 (2014 - 02 - 24) -- May 19, 2014 (2014 - 05 - 19) Judges RuPaul Michelle Visage Santino Rice Host (s)
RuPaul Broadcaster Logo Competitors 14 Winner Bianca Del Rio Origin New York, NY Runner - up Adore Delano Courtney Act Chronology ◀ Season 6 ▶
</item 35>

<item 36>
Tim Long
Tim Long (born June 14, 1969) is a comedy writer born in Brandon, Manitoba, Canada. Tim calls Exeter, Ontario, Canada his home town and has written for "The
Simpsons", "Politically Incorrect", "Spy Magazine" and the "Late Show with David Letterman". Currently credited as a consulting producer on "The Simpsons", Long
was - until Season 20 - credited as an executive producer. His work has also recently appeared in the New York Times and The New Yorker. He also wrote the
episode "Mr Roboto" for YTV's "Mr. Young".
</item 36>

<item 37>
Real Time with Bill Maher
2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 TBA January 20, 2017
(2017 - 01 - 20) TBA
</item 37>

<item 38>
America's Got Talent
During seasons one through six (2006 -- 11), the live shows were filmed at Stage 36 of CBS Television City in Los Angeles. In season seven (2012), the live
shows were held at the New Jersey Performing Arts Center in Newark. From seasons eight through ten (2013 -- 15), live performances were held at Radio City Music
Hall in New York. From season eleven (2016) onwards the live shows are being held at the Dolby Theatre.
</item 38>

<item 39>
Who's the Boss?
By the fall of 1990, with Samantha beginning college and Jonathan in high school, Who's the Boss?, like other series getting on in years, added a new younger
cast member. Producers brought in five - year - old Billy (Jonathan Halyalkar), a kid from the Micellis' old Brooklyn neighborhood, whose grandmother left Billy
in Tony's care. He moved in with the Bower family in season 7. Billy was a comic foil to Tony, but also attempted to get into the mix in other characters'
storylines. He only lasted that season, however. In the E! True Hollywood Story about the series, Katherine Helmond remarked that Halyalkar was a gifted
performer, but had difficulty catching up to the pace of the acting and timing the senior cast members had long established with each other. He was written out
of the show at the end of the season. In the beginning of season 8, it was briefly explained that Billy had gone to live with another foster family.
</item 39>

<item 40>
In Real Life (band)
The 10 - episode season began with 30 young male vocalists competing to become a member of the new five - piece boy band. Each week, the boys would rotate into
different groups and perform, at the end, the ``architects ''would put either two or three boys up for elimination and through live voting, a boy would be saved
by America. At the end of the season, the final five remaining boys would form the boy band and receive a recording contract with Hollywood Records After a 24 -
hour voting period the week before, it was announced at the final live show on August 24, 2017 that Tutton, Perez, Ramos, Calderon, and Conor were the winning
members and formed In Real Life. There, they premiered their debut single,`` Eyes Closed''. In Real Life performed live on Total Request Live in November 2017,
Good Morning America in December 2017, on Live with Kelly and Ryan and Jimmy Kimmel Live in February 2018, and performed ``How Badly ''on Despierta América in
April 2018. In 2018, the band released the singles`` Tattoo (How 'Bout You)'' and ``How Badly ''.
</item 40>

<item 41>
Real Time with Bill Maher
2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 35 January 20, 2017 (2017
- 01 - 20) November 17, 2017 (2017 - 11 - 17) 16 TBA January 19, 2018 (2018 - 01 - 19) TBA
</item 41>

<item 42>
Perfect Strangers (TV series)
The start of season 3 in fall 1987 found Larry and Balki in a new, larger apartment where Balki had his own room instead of sleeping on a fold - out sofa.
External shots clearly depict a new apartment building. According to season 6, episode 13, Larry and Balki's address is 711 Coldwell Street, Apt # 209, Chicago,
Illinois. The characters never made reference to the move, and Jennifer and Mary Anne were still co-tenants in the new surroundings.
</item 42>

<item 43>
This Is Us
Most episodes feature a storyline taking place in the present (2016 -- 2018, contemporaneous with airing) and a storyline taking place at a set time in the
past; but some episodes are set in one time period or use multiple flashback time periods. Flashbacks often focus on Jack and Rebecca c. 1980 both before and
after their babies' birth, or on the family when the Big Three are children (at least ages 8 -- 10) or adolescents; these scenes usually take place in
Pittsburgh, where the Big Three are born and raised. Various other time periods and locations have also served as settings. Recently, the show has flashed back
to follow the lives of newer characters, such as Randall's foster child, Deja. As adults, Kate lives in Los Angeles, Randall and his family are in New Jersey,
and Kevin relocates from Los Angeles to New York City.
</item 43>

<item 44>
Whose Line Is It Anyway? (American TV series)
Whose Line Is It Anyway? Genre Comedy Created by Dan Patterson Mark Leveson Presented by Drew Carey Aisha Tyler Starring Ryan Stiles Colin Mochrie Wayne Brady
Country of origin United States Original language (s) English No. of seasons 14 No. of episodes 314 (list of episodes) Production Running time 22 minutes
Production company (s) Hat Trick Productions Warner Bros. Television Angst Productions Warner Horizon Television Release Original network ABC (1998 -- 2004) ABC
Family (2005 -- 2007) The CW (2013 --) Picture format 4: 3 (ABC) HDTV 1080i (The CW) Original release August 5, 1998 (1998 - 08 - 05) -- present Chronology
Related shows Whose Line Is It Anyway? (UK TV series) External links Website
</item 44>

<item 45>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 45>

<item 46>
Murphy Brown
In the show's 1991 -- 92 season, Murphy became pregnant. When her baby's father (ex-husband and current underground radical Jake Lowenstein) expressed his
unwillingness to give up his own lifestyle to be a parent, Murphy chose to have the child and raise it alone. Another major fiction - reality blending came at
Murphy's baby shower: the invited guests were journalists Katie Couric, Joan Lunden, Paula Zahn, Mary Alice Williams and Faith Daniels, who treated the
fictional Murphy and Corky as friends and peers.
</item 46>

<item 47>
Dancing with the Stars (American season 24)
2017 1.8 6 11.18 2 (tied) N / A 1.95 N / A 13.15 6`` Week 6: Boy Bands vs. Girl Groups Night'' April 24, 2017 1.6 6 10.35 7 N / A N / A N / A N / A 7 ``Week 7:
A Night at the Movies Night ''May 1, 2017 1.6 6 10.31 8 (tied) N / A N / A N / A N / A 8`` Week 8: Quarterfinals'' May 8, 2017 1.5 6 9.95 10 (tied) N / A N / A
N / A N / A 9 ``Week 9: Semifinals ''May 15, 2017 1.5 5 10.07 7 (tied) N / A N / A N / A N / A 10`` Week 10: The Finals'' May 22, 2017 1.
</item 47>

<item 48>
Anthony Bourdain: Parts Unknown
Anthony Bourdain: Parts Unknown is an American travel and food show on CNN which premiered on April 14, 2013. In the show, Anthony Bourdain travels the world
uncovering lesser-known places and exploring their cultures and cuisine. The show won ten Primetime Emmy Awards out of 31 nominations, as well as a 2013 Peabody
Award. The digital series Explore Parts Unknown, an editorial partnership with Roads & Kingdoms, won a Primetime Emmy Award for Outstanding Short Form
Nonfiction or Reality Series. Parts Unknown aired the last collection of episodes on CNN in the autumn of 2018. The series finale, titled "Lower East Side" —
bringing Bourdain's culinary travelogue full circle back to Bourdain's hometown of New York — aired November 11, 2018.
</item 48>
=== END ITEM id=3282e468b161040b ===

=== ITEM id=a0eaf74bcc7bd2c1 ===
Gold sentences and facts:
Sentence 0: Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a return train ticket to Venice.[citation needed]
  Fact 0.0: Pope Pius XII died on 9 October 1958.
  Fact 0.1: Roncalli watched the live funeral on his last full day in Venice, 11 October.
  Fact 0.2: Roncalli's journal was specifically concerned with the funeral.
  Fact 0.3: Roncalli's journal was specifically concerned with the abused state of the late pontiff's corpse.
  Fact 0.4: Roncalli left Venice for the conclave in Rome well aware that he was papabile.
  Fact 0.5: Roncalli was elected pope after eleven ballots.
  Fact 0.6: Roncalli was elected to succeed the late Pius XII.
  Fact 0.7: Roncalli's election came as no surprise to him.
  Fact 0.8: Roncalli had arrived at the Vatican with a return train ticket to Venice.
Sentence 1: The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned a second version in 1567 for the basilica at El Escorial.
  Fact 1.0: The Martyrdom of Saint Lawrence is a painting by Titian.
  Fact 1.1: The Martyrdom of Saint Lawrence is a painting from 1558.
  Fact 1.2: The Martyrdom of Saint Lawrence is now in the church of I Gesuiti in Venice.
  Fact 1.3: The Martyrdom of Saint Lawrence impressed Philip II of Spain.
  Fact 1.4: Philip II of Spain commissioned a second version of The Martyrdom of Saint Lawrence.
  Fact 1.5: Philip II commissioned the second version in 1567.
  Fact 1.6: The second version was made for the basilica at El Escorial.
Sentence 2: Venus with a Mirror (about 1555) is a painting by Titian, now in the National Gallery of Art in Washington, DC, and it is considered to be one of the collection's highlights.
  Fact 2.0: Venus with a Mirror is a painting by Titian.
  Fact 2.1: Venus with a Mirror dates from about 1555.
  Fact 2.2: Venus with a Mirror is now in the National Gallery of Art in Washington, DC.
  Fact 2.3: Venus with a Mirror is considered one of the collection's highlights.

Retrieved items:
<item 1>
Roncalli High School (Indiana)
Roncalli High School is a Catholic high school located in Indianapolis, Indiana. It is located on the south side of Indianapolis and run by the Roman Catholic
Archdiocese of Indianapolis. Roncalli is named for Pope John XXIII, Angelo Giuseppe Roncalli.
</item 1>

<item 2>
The Feast in the House of Levi
The Feast in the House of Levi or Christ in the House of Levi is a 1573 painting by Italian painter Paolo Veronese and one of the largest canvases of the 16th
century, measuring . It is now in the Gallerie dell'Accademia in Venice. It was painted by Veronese for the rear wall of the refectory of the Basilica di Santi
Giovanni e Paolo, a Dominican friary, as a "Last Supper", to replace an earlier work by Titian destroyed in the fire of 1571.
</item 2>

<item 3>
Venus with a Mirror
Venus with a Mirror (about 1555) is a painting by Titian, now in the National Gallery of Art in Washington, DC, and it is considered to be one of the
collection's highlights.
</item 3>

<item 4>
Ambroise-Marie Carré
Both before and after the war, he preached many sermons and participated in conferences in France and abroad (especially in the Netherlands, Switzerland, Italy,
and Belgium). He preached the Lenten sermons many times at Notre Dame de Paris, and in 1964, Paul VI called him to present spiritual exercises at the Vatican.
He was elected to the Académie française on 26 June 1975, replacing Jean Cardinal Daniélou, a post he held until his death on 15 January 2004 at Ancourt, in
France.
</item 4>

<item 5>
Alessandro Zezzos
He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice. In 1873, he exhibited in Venice: "Né
sposo né figlio" and "Scena famigliare". In 1877 at Paris, "Les saltimbanques" and "Les pingeons de Saint Marc". He was active as a painter in Venice. Among his
watercolors are "Le rondini", exhibited at 1880 at Turin; "Una calle", exhibited at the 1891 Mostra Triennale of the Brera Academy. In 1881 at Milan, displayed
the paintings: "Mercante di ventagli"; "At the Predica", "Half-figure of a Girl"; and "Popolana". In 1883 in Rome, exhibited: "The Lovers". He painted "Love
Letter", "Una fuga nel 1700"; and "The Dockside of San Marco".
</item 5>

<item 6>
Rondanini Pietà
The Rondanini Pietà is a marble sculpture that Michelangelo worked on from 1552 until the last days of his life, in 1564. Several sources indicate that there
were actually three versions, with this one being the last. The name Rondanini refers to the fact that the sculpture stood for centuries in the courtyard at the
Palazzo Rondanini in Rome. Certain sources point out that biographer Giorgio Vasari had referred to this Pietà in 1550, suggesting that the first version may
already have been underway at that time. The work is now in the Museum of Rondanini Pietà of Sforza Castle in Milan.
</item 6>

<item 7>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 7>

<item 8>
Pope John XXIII
In February 1939, he received news from his sisters that his mother was dying. On 10 February 1939, Pope Pius XI died. Roncalli was unable to see his mother for
the end as the death of a pontiff meant that he would have to stay at his post until the election of a new pontiff. Unfortunately, she died on 20 February 1939,
during the nine days of mourning for the late Pius XI. He was sent a letter by Cardinal Eugenio Pacelli, and Roncalli later recalled that it was probably the
last letter Pacelli sent until his election as Pope Pius XII on 2 March 1939. Roncalli expressed happiness that Pacelli was elected, and, on radio, listened to
the coronation of the new pontiff.
</item 8>

<item 9>
Pope John XXIII
Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was
specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was
papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a
return train ticket to Venice.[citation needed]
</item 9>

<item 10>
Alessandro Zezzos
He sent to Paris in 1877-1878, the paintings: "Pigeons of St Mark", "El-Mazrama" (Mouchoir of the Sultan), "Los Saltimbanques", and "A venetian - A Daughter of
the People".
</item 10>
=== END ITEM id=a0eaf74bcc7bd2c1 ===

=== ITEM id=cf5137b0ebb841e9 ===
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
Daylight saving time
In the case of the United States where a one-hour shift occurs at 02:00 local time, in spring the clock jumps forward from the last moment of 01:59 standard
time to 03:00 DST and that day has 23 hours, whereas in autumn the clock jumps backward from the last moment of 01:59 DST to 01:00 standard time, repeating that
hour, and that day has 25 hours. A digital display of local time does not read 02:00 exactly at the shift to summer time, but instead jumps from 01:59:59.9
forward to 03:00:00.0.
</item 1>

<item 2>
Daylight saving time
The war's end swung the pendulum back. Farmers continued to dislike DST, and many countries repealed it after the war. Britain was an exception: it retained DST
nationwide but over the years adjusted transition dates for several reasons, including special rules during the 1920s and 1930s to avoid clock shifts on Easter
mornings. The US was more typical: Congress repealed DST after 1919. President Woodrow Wilson, like Willett an avid golfer, vetoed the repeal twice but his
second veto was overridden. Only a few US cities retained DST locally thereafter, including New York so that its financial exchanges could maintain an hour of
arbitrage trading with London, and Chicago and Cleveland to keep pace with New York. Wilson's successor Warren G. Harding opposed DST as a "deception".
Reasoning that people should instead get up and go to work earlier in the summer, he ordered District of Columbia federal employees to start work at 08:00
rather than 09:00 during summer 1922. Some businesses followed suit though many others did not; the experiment was not repeated.
</item 2>

<item 3>
Bernhard Lichtenberg
The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces
of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
</item 3>

<item 4>
The Book Thief (film)
The Book Thief is a 2013 World War II war drama film directed by Brian Percival and starring Geoffrey Rush, Emily Watson, and Sophie Nélisse. The film is based
on the 2005 novel The Book Thief by Markus Zusak and adapted by Michael Petroni. The film is about a young girl living with her adoptive German family during
the Nazi era. Taught to read by her kind - hearted foster father, the girl begins ``borrowing ''books and sharing them with the Jewish refugee being sheltered
by her foster parents in their home. The film features a musical score by Oscar - winning composer John Williams.
</item 4>

<item 5>
Daylight saving time by country
Australia Oceania Austral / South First Sunday October First Sunday April Main article: Daylight saving time in Australia DST used only in Australian Capital
Territory, Jervis Bay Territory, New South Wales, Victoria, Tasmania, South Australia and Lord Howe Island.
</item 5>

<item 6>
Daylight saving time in the United States
Daylight saving time starts on the second Sunday in March and ends on the first Sunday in November, with the time changes taking place at 2: 00 a.m. local time.
With a mnemonic word play referring to seasons, clocks ``spring forward, fall back ''-- that is, in springtime the clocks are moved forward from 2: 00 a.m. to
3: 00 a.m. and in fall they are moved back from 2: 00 a.m. to 1: 00 a.m. Daylight saving time lasts for a total of 34 weeks (238 days) every year, about 65% of
the entire year.
</item 6>

<item 7>
The Final Testament of the Holy Bible
The Final Testament of the Holy Bible is a novel written by James Frey, published by Gagosian Gallery in 2011. The book is published in the UK by John Murray
with the shortened title "The Final Testament".
</item 7>

<item 8>
The Night in Lisbon
The Night in Lisbon () is a novel by Erich Maria Remarque published in 1962. It revolves around the plight of two German refugees in the opening months of World
War II. One of the refugees relates their story during the course of a single night in Lisbon in 1942. The story he recounts is mainly a romantic one, and also
contains a lot of action with arrests, escapes and near-misses. The novel is realistic, Remarque was himself a German refugee (although the novel is fictional
and only loosely based on the experience of Remarque's friend, novelist Hans Habe), and provides insight into refugee life in Europe during the early days of
the war. The book completed what was known as Remarque’s "emigre trilogy" along with "Flotsam" and "Arch of Triumph". It was Remarque's last completed work.
</item 8>

<item 9>
The Book Thief (film)
The Book Thief Theatrical release poster Directed by Brian Percival Produced by Karen Rosenfelt Ken Blancato Screenplay by Michael Petroni Trudy White (novel)
Based on The Book Thief by Markus Zusak Starring Geoffrey Rush Emily Watson Sophie Nélisse Narrated by Roger Allam Music by John Williams Cinematography Florian
Ballhaus Edited by John Wilson Production company Fox 2000 Pictures Sunswept Entertainment Studio Babelsberg TSG Entertainment Distributed by 20th Century Fox
Release date October 3, 2013 (2013 - 10 - 03) (Mill Valley Film Festival) November 27, 2013 (2013 - 11 - 27) (United States) Running time 130 minutes Country
United States Germany Language English German Budget $19 million Box office $76.6 million
</item 9>

<item 10>
Daylight saving time in the United States
By the Energy Policy Act of 2005, daylight saving time (DST) was extended in the United States beginning in 2007. As from that year, DST begins on the second
Sunday of March and ends on the first Sunday of November. In years when April 1 falls on Monday through Wednesday, these changes result in a DST period that is
five weeks longer; in all other years the DST period is instead four weeks longer. In 2008 daylight saving time ended at 2: 00 a.m. DST (0200) (1: 00 a.m. ST)
on Sunday, November 2, and in 2009 it began at 2: 00 a.m. (3: 00 a.m. DST) on Sunday, March 8. Wyoming Senator Michael Enzi and Michigan Representative Fred
Upton advocated the extension from October into November especially to allow children to go trick - or - treating in more daylight.
</item 10>

<item 11>
Autumn
In North America, traditionally autumn starts on September 21 and ends on December 21. It is considered to start with the September equinox (21 to 24 September)
and end with the winter solstice (21 or 22 December). Popular culture in the United States associates Labor Day, the first Monday in September, as the end of
summer and the start of autumn; certain summer traditions, such as wearing white, are discouraged after that date. As daytime and nighttime temperatures
decrease, trees shed their leaves. In traditional East Asian solar term, autumn starts on or around 8 August and ends on or about 7 November. In Ireland, the
autumn months according to the national meteorological service, Met Éireann, are September, October and November. However, according to the Irish Calendar,
which is based on ancient Gaelic traditions, autumn lasts throughout the months of August, September and October, or possibly a few days later, depending on
tradition. In Australia and New Zealand, autumn officially begins on 1 March and ends on 31 May.
</item 11>

<item 12>
Time in New Zealand
During summer months -- from the last Sunday in September until the first Sunday in April -- daylight saving time is observed and clocks are advanced one hour.
New Zealand Daylight Time (NZDT) is 13 hours ahead of UTC, and Chatham Daylight Time (CHADT) 13 hours 45 minutes ahead.
</item 12>

<item 13>
British Summer Time
BST begins at 01: 00 GMT on the last Sunday of March and ends at 01: 00 GMT (02: 00 BST) on the last Sunday of October. Since 22 October 1995, the starting and
finishing times of daylight saving time across the European Union have been aligned -- for instance Central European Summer Time begins and ends on the same
Sundays at exactly the same time (that is, 02: 00 CET, which is 01: 00 GMT). Between 1972 and 1995, BST began and ended at 02: 00 GMT on the third Sunday in
March (or second Sunday when Easter fell on the third) and fourth Sunday in October.
</item 13>

<item 14>
The Messenger (Zusak novel)
The Messenger is a 2002 Novel by Markus Zusak, and winner of the 2003 Children's Book Council of Australia Book of the Year Award.
</item 14>

<item 15>
Daylight saving time in Australia
The choice of whether to use daylight saving time (DST) in Australia is a matter for the individual states and territories. However, during World War I and
World War II all states and territories had daylight saving. In 1968 Tasmania became the first state since the war to practise daylight saving. In 1971, New
South Wales, Victoria, Queensland, South Australia, and the Australian Capital Territory followed Tasmania by observing daylight saving. Western Australia and
the Northern Territory did not. Queensland abandoned daylight saving time in 1972. Queensland and Western Australia have observed daylight saving over the past
40 years from time to time on trial bases.
</item 15>

<item 16>
Daylight saving time in the United States
In the U.S., daylight saving time starts on the second Sunday in March and ends on the first Sunday in November, with the time changes taking place at 2: 00
a.m. local time. With a mnemonic word play referring to seasons, clocks ``spring forward, fall back ''-- that is, in springtime the clocks are moved forward
from 2: 00 a.m. to 3: 00 a.m. and in fall they are moved back from 2: 00 a.m. to 1: 00 a.m. Daylight saving time lasts for a total of 34 weeks (238 days) every
year, about 65% of the entire year.
</item 16>

<item 17>
Daylight saving time
As explained by Richard Meade in the English Journal of the (American) National Council of Teachers of English, the form daylight savings time (with an "s") was
already in 1978 much more common than the older form daylight saving time in American English ("the change has been virtually accomplished"). Nevertheless, even
dictionaries such as Merriam-Webster's, American Heritage, and Oxford, which describe actual usage instead of prescribing outdated usage (and therefore also
list the newer form), still list the older form first. This is because the older form is still very common in print and preferred by many editors. ("Although
daylight saving time is considered correct, daylight savings time (with an "s") is commonly used.") The first two words are sometimes hyphenated
(daylight-saving[s] time). Merriam-Webster's also lists the forms daylight saving (without "time"), daylight savings (without "time"), and daylight time.
</item 17>

<item 18>
Daylight saving time
Start and end dates vary with location and year. Since 1996 European Summer Time has been observed from the last Sunday in March to the last Sunday in October;
previously the rules were not uniform across the European Union. Starting in 2007, most of the United States and Canada observe DST from the second Sunday in
March to the first Sunday in November, almost two-thirds of the year. The 2007 US change was part of the Energy Policy Act of 2005; previously, from 1987
through 2006, the start and end dates were the first Sunday in April and the last Sunday in October, and Congress retains the right to go back to the previous
dates now that an energy-consumption study has been done. Proponents for permanently retaining November as the month for ending DST point to Halloween as a
reason to delay the change in order to allow extra daylight for the evening of October 31.
</item 18>

<item 19>
Daylight saving time in Mexico
Mexico adopted daylight saving time (Spanish: horario de verano) nationwide in 1996, even in its tropical regions, because of its increasing economic ties to
the United States. Although the United States has changed the schedule for DST beginning in 2007, only the municipalities located less than 20 km from the
border have adopted the change. Daylight saving time for Mexico begins the first Sunday of April and ends last Sunday of October; and is usually referred to as
the ``Summer Schedule ''(Horario de Verano). Add one hour.
</item 19>

<item 20>
Love and Death in a Hot Country
A Hot Country (published as Love and Death in a Hot Country in the US) was the last novel to be written by Shiva Naipaul and also his shortest in length. It was
published in 1983.
</item 20>
=== END ITEM id=cf5137b0ebb841e9 ===

=== ITEM id=4ed3331fbd43d93a ===
Gold sentences and facts:
Sentence 0: The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
  Fact 0.0: Marchese Camillo Serafini held the post of Governor of Vatican City from the foundation of the state in 1929 until his death in 1952.
  Fact 0.1: No successor was appointed to the post of Governor of Vatican City.
  Fact 0.2: The post of Governor of Vatican City was not mentioned in the Fundamental Law of Vatican City State.
  Fact 0.3: Pope John Paul II issued the Fundamental Law of Vatican City State on 26 November 2000.
  Fact 0.4: The Fundamental Law of Vatican City State entered into force on 22 February 2001.
Sentence 1: Pacem in terris () was a papal encyclical issued by Pope John XXIII on 11 April 1963 on the rights and obligations of individuals and of the state, as well as the proper relations between states. It emphasized human dignity and equality among all people, and made mention of issues such as the rights of women, nuclear non-proliferation, and the United Nations, all of which it endorsed. It was the last encyclical drafted by John XXIII, who had been diagnosed with cancer in September 1962 and died two months after the encyclical's completion. Biographer Peter Hebblethwaite called it Pope John's "last will and testament". Published on Holy Thursday, the Pope called it his "Easter gift".
  Fact 1.0: Pacem in terris was a papal encyclical issued by Pope John XXIII on 11 April 1963.
  Fact 1.1: Pacem in terris concerned the rights and obligations of individuals and of the state, as well as the proper relations between states.
  Fact 1.2: Pacem in terris emphasized human dignity and equality among all people.
  Fact 1.3: Pacem in terris made mention of issues such as the rights of women, nuclear non-proliferation, and the United Nations.
  Fact 1.4: Pacem in terris endorsed the issues it mentioned.
  Fact 1.5: Pacem in terris was the last encyclical drafted by John XXIII.
  Fact 1.6: John XXIII had been diagnosed with cancer in September 1962.
  Fact 1.7: John XXIII died two months after the completion of Pacem in terris.
  Fact 1.8: Biographer Peter Hebblethwaite called Pacem in terris Pope John's "last will and testament".
  Fact 1.9: Pacem in terris was published on Holy Thursday.
  Fact 1.10: The Pope called Pacem in terris his "Easter gift".
Sentence 2: Pope John XXIII (25 November 1881 – 3 June 1963) and Pope John Paul II (18 May 1920 – 2 April 2005) reigned as popes of the Roman Catholic Church and the sovereigns of Vatican City (respectively from 1958 to 1963 and 1978 to 2005). Their canonizations were held on 27 April 2014. The decision to canonize was made official by Pope Francis on 5 July 2013 following the recognition of a miracle attributed to the intercession of John Paul II, while John XXIII was canonized for his merits of opening the Second Vatican Council. The date of the canonization was assigned on 30 September 2013.
  Fact 2.0: Pope John XXIII (25 November 1881 – 3 June 1963) reigned as pope of the Roman Catholic Church and sovereign of Vatican City from 1958 to 1963.
  Fact 2.1: Pope John Paul II (18 May 1920 – 2 April 2005) reigned as pope of the Roman Catholic Church and sovereign of Vatican City from 1978 to 2005.
  Fact 2.2: The canonizations of Pope John XXIII and Pope John Paul II were held on 27 April 2014.
  Fact 2.3: Pope Francis made the decision to canonize official on 5 July 2013.
  Fact 2.4: The canonization decision followed the recognition of a miracle attributed to the intercession of John Paul II.
  Fact 2.5: John XXIII was canonized for his merits of opening the Second Vatican Council.
  Fact 2.6: The date of the canonization was assigned on 30 September 2013.

Retrieved items:
<item 1>
Governor of Vatican City
The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of
the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued
by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
</item 1>

<item 2>
Canonization of Pope John XXIII and Pope John Paul II
Pope John XXIII (25 November 1881 – 3 June 1963) and Pope John Paul II (18 May 1920 – 2 April 2005) reigned as popes of the Roman Catholic Church and the
sovereigns of Vatican City (respectively from 1958 to 1963 and 1978 to 2005). Their canonizations were held on 27 April 2014. The decision to canonize was made
official by Pope Francis on 5 July 2013 following the recognition of a miracle attributed to the intercession of John Paul II, while John XXIII was canonized
for his merits of opening the Second Vatican Council. The date of the canonization was assigned on 30 September 2013.
</item 2>

<item 3>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 3>

<item 4>
Pope Paul VI
In December 2013, Vatican officials approved a supposed miracle that was attributed to the intercession of the late pontiff which was the curing of an unborn
child in California, U.S.A in the 1990s. It was expected that Pope Francis would approve the miracle in the near future, thus, warranting the beatification of
the late pontiff. In February 2014, it was reported that the consulting Vatican theologians to the Congregation for the Causes of Saints recognized the miracle
attributed to the late pontiff.
</item 4>

<item 5>
Capital punishment in the United States
Previous post-Furman mass clemencies took place in 1986 in New Mexico, when Governor Toney Anaya commuted all death sentences because of his personal opposition
to the death penalty. In 1991, outgoing Ohio Governor Dick Celeste commuted the sentences of eight prisoners, among them all four women on the state's death
row. And during his two terms (1979–1987) as Florida's Governor, Bob Graham, although a strong death penalty supporter who had overseen the first post-Furman
involuntary execution as well as 15 others, agreed to commute the sentences of six people on the grounds of "possible innocence" or "disproportionality."
</item 5>

<item 6>
Pope John XXIII
In February 1939, he received news from his sisters that his mother was dying. On 10 February 1939, Pope Pius XI died. Roncalli was unable to see his mother for
the end as the death of a pontiff meant that he would have to stay at his post until the election of a new pontiff. Unfortunately, she died on 20 February 1939,
during the nine days of mourning for the late Pius XI. He was sent a letter by Cardinal Eugenio Pacelli, and Roncalli later recalled that it was probably the
last letter Pacelli sent until his election as Pope Pius XII on 2 March 1939. Roncalli expressed happiness that Pacelli was elected, and, on radio, listened to
the coronation of the new pontiff.
</item 6>

<item 7>
Graph query row:
person: Pope John XXIII
death_date: 3 June 1963
occupation: pope
relationship: RELATED_TO
role: None
fact: None
relation: None
related_entity: Vatican City
related_date: None
</item 7>

<item 8>
Pope John XXIII
Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was
specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was
papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a
return train ticket to Venice.[citation needed]
</item 8>

<item 9>
Pacem in terris
Pacem in terris () was a papal encyclical issued by Pope John XXIII on 11 April 1963 on the rights and obligations of individuals and of the state, as well as
the proper relations between states. It emphasized human dignity and equality among all people, and made mention of issues such as the rights of women, nuclear
non-proliferation, and the United Nations, all of which it endorsed. It was the last encyclical drafted by John XXIII, who had been diagnosed with cancer in
September 1962 and died two months after the encyclical's completion. Biographer Peter Hebblethwaite called it Pope John's "last will and testament". Published
on Holy Thursday, the Pope called it his "Easter gift".
</item 9>

<item 10>
Taddeo d'Este
Taddeo d'Este died suddenly while attempting to take Mozzanica on 21 June 1448. His state funeral was held in Brescia.
</item 10>
=== END ITEM id=4ed3331fbd43d93a ===
