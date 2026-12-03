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

=== ITEM id=7af3b4c3b5652c59 ===
Gold sentences and facts:
Sentence 0: ``Niagara ''The Office episode Episode no. Season 6 Episode 4 / 5 Directed by Paul Feig Written by Greg Daniels Mindy Kaling Production code 604 / 605 Original air date October 8, 2009 Running time 44 minutes Guest appearance (s) Linda Purl as Helene Beesly Anna Camp as Penny Beesly Kelen Coleman as Isabel Poreba Tug Coker as Pete Halpert Michelle Gunn as the hotel receptionist Rick Overton as William Beesly Robert Pine as Gerald Halpert Blake Robbins as Tom Halpert Bobby Ray Shafer as Bob Vance Perry Smith as Betsy Halpert Peggy Stewart as Sylvia Episode chronology ← Previous`` The Promotion'' Next → ``Mafia ''The Office (U.S. season 6) List of The Office (U.S. TV series) episodes
  Fact 0.0: 'Niagara' is an episode of The Office.
  Fact 0.1: 'Niagara' is Season 6 Episode 4 / 5 of The Office.
  Fact 0.2: 'Niagara' was directed by Paul Feig.
  Fact 0.3: 'Niagara' was written by Greg Daniels and Mindy Kaling.
  Fact 0.4: 'Niagara' has production code 604 / 605.
  Fact 0.5: 'Niagara' originally aired October 8, 2009.
  Fact 0.6: 'Niagara' has a running time of 44 minutes.
  Fact 0.7: Linda Purl guest-starred as Helene Beesly in 'Niagara'.
  Fact 0.8: Anna Camp guest-starred as Penny Beesly in 'Niagara'.
  Fact 0.9: Kelen Coleman guest-starred as Isabel Poreba in 'Niagara'.
  Fact 0.10: Tug Coker guest-starred as Pete Halpert in 'Niagara'.
  Fact 0.11: Michelle Gunn guest-starred as the hotel receptionist in 'Niagara'.
  Fact 0.12: Rick Overton guest-starred as William Beesly in 'Niagara'.
  Fact 0.13: Robert Pine guest-starred as Gerald Halpert in 'Niagara'.
  Fact 0.14: Blake Robbins guest-starred as Tom Halpert in 'Niagara'.
  Fact 0.15: Bobby Ray Shafer guest-starred as Bob Vance in 'Niagara'.
  Fact 0.16: Perry Smith guest-starred as Betsy Halpert in 'Niagara'.
  Fact 0.17: Peggy Stewart guest-starred as Sylvia in 'Niagara'.
  Fact 0.18: The episode before 'Niagara' is 'The Promotion'.
  Fact 0.19: The episode after 'Niagara' is 'Mafia'.
  Fact 0.20: 'Niagara' is part of The Office (U.S. season 6).
  Fact 0.21: 'Niagara' is listed in the List of The Office (U.S. TV series) episodes.
Sentence 1: The ``will they or wo n't they ''tension between Jim and Pam is a strong storyline in the early episodes of The Office, encompassing much of Seasons 1 to 3. In the opener of Season 4, the two characters are revealed to be dating, and as such, other character romances, such as the romance between fellow co-workers Dwight Schrute and Angela Martin, begin to move more toward the forefront of episodes. In Season 6, Jim and Pam are married in the season's 4th and 5th episodes (hour long), a feat considered noteworthy by many television critics, as bringing together the two lead love interests in a television series is often thought to be a risky venture. Their child is born in the second half of the season, during another hour long,`` The Delivery''. Pam and Jim's second child is born during season 8. In season 9, their marriage becomes strained when Jim takes up a second job in Philadelphia. They ultimately decide to leave Dunder Mifflin together so Jim can pursue his dream job.
  Fact 1.0: The 'will they or won't they' tension between Jim and Pam is a strong storyline in the early episodes of The Office.
  Fact 1.1: The Jim and Pam storyline encompasses much of Seasons 1 to 3.
  Fact 1.2: In the opener of Season 4, Jim and Pam are revealed to be dating.
  Fact 1.3: As a result, other character romances, such as the romance between Dwight Schrute and Angela Martin, move more toward the forefront of episodes.
  Fact 1.4: Dwight Schrute and Angela Martin are fellow co-workers.
  Fact 1.5: In Season 6, Jim and Pam are married in the season's 4th and 5th episodes, which are hour long.
  Fact 1.6: Bringing together the two lead love interests in a television series is considered noteworthy by many television critics.
  Fact 1.7: Bringing together the two lead love interests in a television series is often thought to be a risky venture.
  Fact 1.8: Jim and Pam's child is born in the second half of Season 6.
  Fact 1.9: Jim and Pam's child is born during another hour-long episode, 'The Delivery'.
  Fact 1.10: Pam and Jim's second child is born during season 8.
  Fact 1.11: In season 9, Jim takes up a second job in Philadelphia.
  Fact 1.12: In season 9, Jim and Pam's marriage becomes strained.
  Fact 1.13: Jim and Pam ultimately decide to leave Dunder Mifflin together.
  Fact 1.14: Jim and Pam decide to leave Dunder Mifflin so Jim can pursue his dream job.

Retrieved items:
<item 1>
1992 US Open – Women's Doubles
Pam Shriver and Natasha Zvereva were the defending champions but they competed with different partners that year, Shriver with Martina Navratilova and Zvereva
with Gigi Fernández.
</item 1>

<item 2>
List of Bewitched characters
Louise Tate (Irene Vernon, and, after Vernon's departure from the show, Kasey Rogers) is Larry's wife and Samantha's closest mortal friend. Louise Tate was
played by Irene Vernon during the first two seasons and then replaced by Kasey Rogers, who wore a short black wig to appear similar to Vernon. According to
Rogers,
</item 2>

<item 3>
Callie Torres
Callie and Arizona have a five - year relationship, ultimately marrying in the seventh season and divorcing in the eleventh season. Callie starts a new
relationship with Penny Blake and leaves to go to New York with her in the twelfth - season finale. Shonda Rhimes spoke on Ramirez's abrupt departure, saying,
``This one was different because it was n't a big planned thing. I had a different plan going and when Sara came in and said, 'I really need to take this
break,' I was lucky that we'd shot the end of the season with her going to New York. ''
</item 3>

<item 4>
Fiz Brown
Fiz initially appeared as a troubled teenager briefly fostered by Roy (David Neilson) and Hayley Cropper (Julie Hesmondhalgh) at the age of 15. She later
started working at the Underworld factory. Fiz was involved in a murder storyline in which her husband John Stape (Graeme Hawley), committed three murders and
had Fiz help him bury the bodies. She had to implicate other people in order to cover for John. She gave birth to her daughter Hope prematurely, in the live
50th anniversary episode with McAlpine becoming the first actress to act out a birth live on a soap opera.
</item 4>

<item 5>
Cheaper by the Dozen (2003 film)
But the kids cause trouble at school. Kate hears from the kids about the chaos and comes home to deal with it. Diane decides to create another promotion by
inviting Oprah to tape a segment about the Bakers in their home. Despite coaching from Kate, the Bakers do n't show the family Kate described in her book. With
Mark all agitated due to his frog's death, an altercation occurs before the segment starts, causing it's cancellation. Mark flees from home. Tom finds Mark on a
train. The Baker family reunites, address their issues with each other, & Tom quits his job.
</item 5>

<item 6>
Jenny Slate
Jenny Sarah Slate (born March 25, 1982) is an American comedian, actress, voice actress and author, best known for her role as Donna Stern in Obvious Child, as
well as being the co-creator of the Marcel the Shell with Shoes On short films and children's book series. She is also known for being a cast member on Saturday
Night Live for the 2009 / 10 season and for her appearances in shows such as House of Lies, Married, Parks and Recreation, Bob's Burgers, Hello Ladies, Kroll
Show, and Girls.
</item 6>

<item 7>
Gavin & Stacey
The show was produced by Baby Cow Productions for BBC Wales. It ran for a total of 20 episodes; these were broadcast from 13 May 2007 to 1 January 2010,
comprising three series and two Christmas specials. Initially, the series was shown on BBC Three, but a growing following meant that it was subsequently moved
to BBC Two, and finally BBC One. The last episodes of the final series formed a significant part of the prime time BBC seasonal programming, and were broadcast
on Christmas Day 2009 and New Year's Day 2010.
</item 7>

<item 8>
Who's the Boss?
By the fall of 1990, with Samantha beginning college and Jonathan in high school, Who's the Boss?, like other series getting on in years, added a new younger
cast member. Producers brought in five - year - old Billy (Jonathan Halyalkar), a kid from the Micellis' old Brooklyn neighborhood, whose grandmother left Billy
in Tony's care. He moved in with the Bower family in season 7. Billy was a comic foil to Tony, but also attempted to get into the mix in other characters'
storylines. He only lasted that season, however. In the E! True Hollywood Story about the series, Katherine Helmond remarked that Halyalkar was a gifted
performer, but had difficulty catching up to the pace of the acting and timing the senior cast members had long established with each other. He was written out
of the show at the end of the season. In the beginning of season 8, it was briefly explained that Billy had gone to live with another foster family.
</item 8>

<item 9>
Professional Father
Professional Father is an American situation comedy that aired from January to July 1955 on CBS. The series stars Stephen Dunne. It replaced "That's My Boy" in
the CBS schedule.
</item 9>

<item 10>
The Office (American TV series)
Jim and Pam marry and have a baby named Cecelia Marie Halpert. Meanwhile, Andy and Erin develop mutual interest in one another, but find their inherent
awkwardness inhibits his attempts to ask her out on a date. Rumors of bankruptcy begin to surround Dunder Mifflin, and by Christmas, Wallace announces to the
branch that Dunder Mifflin has accepted a buyout from Sabre Corporation, a printer company. While Wallace and other executives are let go, the Scranton office
survives due to its relative success within the company, and Michael Scott is now the highest level employee at Dunder Mifflin.  In the season finale, Dwight
buys the office park. Michael agrees to make an announcement to the press regarding a case of faulty printers. When Jo Bennet, Sabre CEO, asks how she can repay
him, Michael responds that she could bring Holly back to the Scranton branch.
</item 10>

<item 11>
Dancing with the Stars (American season 24)
2017 1.8 6 11.18 2 (tied) N / A 1.95 N / A 13.15 6`` Week 6: Boy Bands vs. Girl Groups Night'' April 24, 2017 1.6 6 10.35 7 N / A N / A N / A N / A 7 ``Week 7:
A Night at the Movies Night ''May 1, 2017 1.6 6 10.31 8 (tied) N / A N / A N / A N / A 8`` Week 8: Quarterfinals'' May 8, 2017 1.5 6 9.95 10 (tied) N / A N / A
N / A N / A 9 ``Week 9: Semifinals ''May 15, 2017 1.5 5 10.07 7 (tied) N / A N / A N / A N / A 10`` Week 10: The Finals'' May 22, 2017 1.
</item 11>

<item 12>
Don Draper
Don Draper Mad Men character Jon Hamm as Don Draper First appearance ``Smoke Gets in Your Eyes ''(1.01) Last appearance`` Person to Person'' (7.14) Created by
Matthew Weiner Portrayed by Jon Hamm Brandon Killham (Young Dick Whitman) Information Full name Donald Francis Draper Nickname (s) Don, Dick Aliases Richard
Whitman (birth name) Occupation Senior Partner and Creative Director, Sterling Cooper & Partners (season 6 -- present; End of Season 7 Part 1 for Creative
Director) Founding Partner, Sterling Cooper Draper Pryce (seasons 4 -- 6) Creative Director, Sterling Cooper (seasons 1 -- 3) Family Archibald Whitman
Evangeline Abigail Whitman (stepmother) Uncle Mac (stepfather) Spouse (s) Megan Calvet (1965 -- 1970) Betty Hofstadt (1953 -- 1964) Anna M. Draper (widow of
real Don Draper, div. 1953) Children Sally Beth Draper (daughter) Robert ``Bobby ''Draper (son) Eugene Scott Draper (son) Relatives Adam Whitman (half brother)
</item 12>

<item 13>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom starting with season 3) is an American comedy - drama television series developed by
Marti Noxon for the American cable network Bravo. Based on the Girlfriends' Guides book series by Vicki Iovine, the series revolves around Abby McCarthy, a self
- help author who finds solace in new friends and adventures as she faces an impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett,
Necar Zadegan and Paul Adelstein co-star. Janeane Garofalo was part of the main cast for the first seven episodes of season 1 before departing the cast. She was
replaced in episode 8 with Alanna Ubach. Retta recurred during the show's second season before being promoted to the main cast at the start of season 3.
</item 13>

<item 14>
Real Time with Bill Maher
Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01
- 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November
17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008
(2008 - 11 - 14) 7 31 February 20,
</item 14>

<item 15>
One Thrilling Night
The newlywed country bumpkins from Connecticut, Mr. and Mrs. Horace Jason (John Beal and Wanda McKay), check into the Hotel Clarke in New York City, prepared to
spend their first night together as a married couple. It is also their first and last night before Horace joins the Army.
</item 15>

<item 16>
List of Gavin & Stacey episodes
The show was produced by Baby Cow Productions for BBC Wales. It ran for a total of 20 episodes, broadcast from 13 May 2007 to 1 January 2010, comprising three
series and two Christmas specials. Initially, the series was shown on (now digital - only since 2016) channel BBC Three, but a growing following meant that it
was subsequently moved to BBC Two, and finally BBC One. The last episodes of the final series formed a significant part of the prime time BBC seasonal
programming, and were broadcast on Christmas Day 2009 and New Year's Day 2010.
</item 16>

<item 17>
Niagara (The Office)
``Niagara ''The Office episode Episode no. Season 6 Episode 4 / 5 Directed by Paul Feig Written by Greg Daniels Mindy Kaling Production code 604 / 605 Original
air date October 8, 2009 Running time 44 minutes Guest appearance (s) Linda Purl as Helene Beesly Anna Camp as Penny Beesly Kelen Coleman as Isabel Poreba Tug
Coker as Pete Halpert Michelle Gunn as the hotel receptionist Rick Overton as William Beesly Robert Pine as Gerald Halpert Blake Robbins as Tom Halpert Bobby
Ray Shafer as Bob Vance Perry Smith as Betsy Halpert Peggy Stewart as Sylvia Episode chronology ← Previous`` The Promotion'' Next → ``Mafia ''The Office (U.S.
season 6) List of The Office (U.S. TV series) episodes
</item 17>

<item 18>
Quagmire's Mom
``Quagmire's Mom ''Family Guy episode Glenn Quagmire and his born - again Christian mother, Crystal Episode no. Season 13 Episode 10 Directed by Greg Colton
Written by Tom Devanney Original air date February 8, 2015 (2015 - 02 - 08) Guest appearance (s) Allison Janney as Crystal Quagmire Emily Osment as Kira Episode
chronology ← Previous`` This Little Piggy'' Next → ``Encyclopedia Griffin ''Family Guy (season 13) List of Family Guy episodes
</item 18>

<item 19>
Dancing with the Stars (American season 24)
2017 1.8 7 10.54 5 (tied) N / A N / A N / A N / A 11 ``Week 10: Season Finale ''May 23, 2017 1.4 5 8.91 7 N / A N / A N / A N / A
</item 19>

<item 20>
Real Time with Bill Maher
2009 (2009 - 02 - 20) October 16, 2009 (2009 - 10 - 16) 8 25 February 19, 2010 (2010 - 02 - 19) November 12, 2010 (2010 - 11 - 12) 9 35 January 14, 2011 (2011 -
01 - 14) November 11, 2011 (2011 - 11 - 11) 10 35 January 13, 2012 (2012 - 01 - 13) November 16, 2012 (2012 - 11 - 16) 11 35 January 18, 2013 (2013 - 01 - 18)
November 22, 2013 (2013 - 11 - 22) 12 35 January 17, 2014 (2014 - 01 - 17) November 21, 2014 (2014 - 11 - 21) 13 35 January 9, 2015 (2015 - 01 - 09) November
20,
</item 20>

<item 21>
The Good Place
When Shawn returns and unexpectedly declares the experiment a success (due to Michael's fake reports), he orders the humans to be brought to the real Bad Place
and the neighborhood destroyed. He also promotes Michael to higher management. The group escapes with Michael's help, and they attempt to get to the Good Place
by appealing to an entity known as the ``Judge ''(Maya Rudolph), who had once created a`` Medium Place'' for exactly one person. When Michael reveals that the
Judge resides in a separate space that can only be reached by a portal in the Bad Place, the group ventures through the Bad Place offices to find it. They make
it to the portal, and Michael sacrifices himself for the others, allowing himself to be captured by Shawn.
</item 21>

<item 22>
A Piñata Named Desire
"A Piñata Named Desire" is the eleventh episode of the sixth season of the animated comedy series "American Dad!". It first aired on Fox in the United States on
February 13, 2011. This episode mainly centers on Roger and Stan, who begin to experience tensions growing against each other for the dominant figure in the
house. Roger becomes tired of Stan's stance as the authoritarian figure of the house, and he challenges Stan's leadership qualities. Stan insists that he is
better at Roger at everything, and he tells him that he has a mission that involves acting. Unknown to Stan, Roger spies on him, only to find out that Stan is a
terrible actor. Roger later boasts to the house that he is a better actor than Stan, but he eventually teaches him to improve his acting skills. Meanwhile,
Steve and his friends plan to throw their last slumber party together.
</item 22>

<item 23>
List of The West Wing characters
Andrea 'Andy' Wyatt is a fictional character in the television serial drama The West Wing, played by Kathleen York. She is a recurring character throughout the
first five seasons and final seventh season. A Democratic member of the United States House of Representatives for the state of Maryland, she is a strong ally
of the Bartlett White House and former wife of communications director, Toby Ziegler.
</item 23>

<item 24>
Bill Fagerbakke
William Mark Fagerbakke (/ ˈfeɪɡərbɑːki /; born October 4, 1957) is an American actor and voice actor. He is best known for his long - running roles as Patrick
Star in the animated series SpongeBob SquarePants and Michael ``Dauber ''Dybinski on the sitcom Coach. He also appeared in 12 episodes of the sitcom How I Met
Your Mother as Marshall Eriksen's father Marvin.
</item 24>

<item 25>
Murphy Brown
In the show's 1991 -- 92 season, Murphy became pregnant. When her baby's father (ex-husband and current underground radical Jake Lowenstein) expressed his
unwillingness to give up his own lifestyle to be a parent, Murphy chose to have the child and raise it alone. Another major fiction - reality blending came at
Murphy's baby shower: the invited guests were journalists Katie Couric, Joan Lunden, Paula Zahn, Mary Alice Williams and Faith Daniels, who treated the
fictional Murphy and Corky as friends and peers.
</item 25>

<item 26>
The Mother (How I Met Your Mother)
Tracy McConnell (colloquial: ``The Mother '') is the title character from the CBS television sitcom How I Met Your Mother. The show, narrated by Future Ted (Bob
Saget), tells the story of how Ted Mosby (Josh Radnor) met The Mother. Tracy McConnell appears in eight episodes, from`` Lucky Penny'' to ``The Time Travelers
'', as an unseen character; she was first seen fully in`` Something New'' and was promoted to a main character in season 9. The Mother is played by Cristin
Milioti.
</item 26>

<item 27>
List of Family Guy cast members
Alex Borstein voices Lois Griffin, Asian correspondent Tricia Takanawa, Loretta Brown and Lois' mother Barbara Pewterschmidt. Borstein was asked to provide a
voice for the pilot while she was working on MADtv. She had not met MacFarlane or seen any of his artwork and said it was ``really sight unseen ''. At the time,
Borstein performed in a stage show in Los Angeles, in which she played a redhead mother whose voice she had based on one of her cousins. The voice was
originally slower (and deeper for the original series), but when MacFarlane heard it, he replied`` Make it a little less fucking annoying... and speed it up, or
every episode will last four hours.''
</item 27>

<item 28>
Pam Beesly
When David Wallace makes an offer to buy the company Michael negotiates in order to get their jobs at Dunder Mifflin back instead, including adding Pam to the
sales team. In ``Company Picnic '', Pam, after dominating the company volleyball tournament, injures her ankle during a game and is taken to the hospital
against her wishes. At the hospital, the camera crew is stationed outside an exam room while a doctor updates Jim and Pam on her condition. There is no audio as
the camera shows Jim and Pam embrace, looking shocked and ecstatic. It is implied that she is pregnant and is confirmed in the Season 6 premiere,`` Gossip''.
</item 28>

<item 29>
Mary Jo Catlett
Mary Jo Catlett (born September 2, 1938) is an American actress. She is notable for her role as housekeeper Pearl Gallagher on the television sitcom Diff'rent
Strokes, and currently for her role as Mrs. Puff in SpongeBob SquarePants, which she has held since the show's debut.
</item 29>

<item 30>
List of Family Guy cast members
The recurring guest voices include Adam Carolla as Death, Patrick Stewart as Susie Swanson, Scott Grimes as Kevin Swanson and Sanaa Lathan as Donna Tubbs Brown.
Previous recurring guests included Phyllis Diller in three episodes as Peter's Mother, Thelma, and Charles Durning as Peter's father, Francis. Both characters
have since died, but Durning returned once to play Francis as a ghost. Early in the show's run, Fred Willard and Jane Lynch had a recurring role as a family of
nudists. James Woods as James Woods.
</item 30>

<item 31>
Silver Spoons
Silver Spoons is an American sitcom that aired on NBC from September 25, 1982 to May 11, 1986, and in first-run syndication from September 15, 1986 to March 4,
1987. The series was produced by Embassy Television for the first four seasons, until Embassy Communications moved the series to syndication.
</item 31>

<item 32>
Lori Alan
Lori Alan (born July 18, 1966) is an American actress, comedian, and voice actress. She has played a long - running role as Pearl Krabs on the animated
television series SpongeBob SquarePants. She also voiced Diane Simmons on Family Guy, the Invisible Woman on The Fantastic Four, and The Boss in the Metal Gear
video game series. Alan is active with animal rescue and politics, and she currently lives in Los Angeles.
</item 32>

<item 33>
Take Your Daughter to Work Day (The Office)
Michael Scott (Steve Carell) is frustrated that Take Your Daughter to Work Day will force him to tone down his office antics. Toby Flenderson (Paul Lieberstein)
and Stanley Hudson (Leslie David Baker) bring their daughters, Sasha (Delaney Ruth Farrell) and Melissa (Jazz Raycole) respectively, Kevin Malone (Brian
Baumgartner) brings his fiancée's daughter, Abby, and Meredith Palmer (Kate Flannery) brings her son, Jake (Spencer Daniels). Pam Beesly (Jenna Fischer) is
determined to befriend one child by the end of the day. She tries with Abby, who instead takes a liking to Jim. Pam watches, clearly endeared to Jim's way with
kids. Sasha walks into Michael's office and plays with his toys, and after his jokes she is quite fond of him. Melissa develops a crush on Ryan Howard (B.J.
Novak) and asks for his number, while Kelly Kapoor (Mindy Kaling) alerts Stanley that Ryan may be up to something.
</item 33>

<item 34>
Dancing with the Stars (American season 24)
Episode Air date Rating / Share (18 -- 49) Viewers (millions) 18 -- 49 rank (Weekly) DVR 18 -- 49 DVR Viewers (millions) Total 18 -- 49 Total Viewers ``Week 1:
Premiere ''March 20, 2017 2.1 7 12.09 6 (tied) N / A 2.18 N / A 14.27`` Week 2'' March 27, 2017 1.7 6 11.12 11 (tied) N / A N / A N / A N / A ``Week 3: Vegas
Night ''April 3, 2017 1.5 5 10.47 13 (tied) N / A N / A N / A N / A`` Week 4: Most Memorable Year Night'' April 10, 2017 1.6 6 10.31 6 (tied) N / A 1.85 N / A
12.16 5 ``Week 5: Disney Night ''April 17, 2017 1.
</item 34>

<item 35>
Barney Stinson
Barney Stinson is one of five main characters on How I Met Your Mother. He is a manipulative, oversexed businessman in his thirties who always wears a suit,
likes women with ``daddy issues ''and is frequently willing to offer his (sometimes hypocritical) opinion. Throughout the earlier seasons, Barney is a huge
womanizer, and has been described as a`` high - functioning sociopath'' by his best friend, Ted Mosby (Josh Radnor). Barney has a plethora of strategies and
rules designed to meet women, sleep with them, and discard them. Through several seasons of the show, four (4) of the main characters are couples, as Ted began
dating Robin Scherbatsky (Cobie Smulders) and Ted's roommate Marshall Eriksen (Jason Segel) becomes engaged and later married to Lily Aldrin (Alyson Hannigan).
This leaves Barney the only single character, and, according to Harris, Barney is ``resentful ''that the other characters have paired up. Later on, in season 5,
he dates Robin. They end up breaking up not long after, once they both realize they are making one another miserable.
</item 35>

<item 36>
Better Call Saul (season 4)
The first and second seasons mainly took place in 2002, with season three advancing the storyline to 2003. The fourth season also takes place mainly in 2003,
with the last three episodes taking place in 2004. In season four, Jimmy (Bob Odenkirk) and Kim (Rhea Seehorn) struggle to cope with Chuck's (Michael McKean)
death. Howard Hamlin (Patrick Fabian) believes that his decision to force Chuck out of HHM led to Chuck's death, and suffers with depression and disengagement
from work. Mike (Jonathan Banks) performs security inspections at Madrigal, disregarding the fact that his consulting contract was supposed to be only a paper
transaction. Gus (Giancarlo Esposito) has his suspicions about Nacho (Michael Mando) after Hector's (Mark Margolis) stroke. Nacho becomes a mole for Gus inside
the Salamanca organization. Gus hires an engineer and construction crew to begin construction of the meth ``superlab ''under the industrial laundry. Lalo
Salamanca (Tony Dalton) arrives to begin running the family's drug business.
</item 36>

<item 37>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 37>

<item 38>
Just Men!
Just Men! is an American game show that aired on NBC Daytime from January 3 to April 1, 1983. The show starred Betty White, who won an Emmy award for her work
on the show, with Steve Day announcing.
</item 38>

<item 39>
Alive and Schticking
"Alive and Schticking" is the season premiere of the American television series "Will & Grace"s eighth season. It was written by Bill Wrubel and directed by
series producer James Burrows. The episode was broadcast live on NBC in the United States on September 29, 2005, and was performed twice by the actors that
evening for the East and West coasts. Alec Baldwin guest starred in "Alive and Schticking" and received an Emmy Award nomination for his performance.
</item 39>

<item 40>
Mirrorball (TV pilot)
Mirrorball was a sitcom pilot in the United Kingdom directed by Adrian Edmondson and written by Jennifer Saunders. It originally aired on 22 December 2000.
</item 40>

<item 41>
Mike and Dave Need Wedding Dates
Principal photography began on May 25, 2015, and lasted through August 13, 2015. On June 2, the main cast began filming in Oahu, Hawaii. On June 3, Efron was
spotted filming. On June 11, Kendrick was spotted filming. On June 12, Efron and DeVine were filming on a Hawaiian beach. On June 15, Efron was on set with
DeVine. On June 16, more filming occurred involving the film's main characters.
</item 41>

<item 42>
Jim Halpert
His character serves as the intelligent, mild - mannered straight man role to Michael, although it is also defined by a rivalrous pranking on fellow salesman
Dwight Schrute and a romantic interest in receptionist Pam Beesly, whom he begins dating in the fourth season, marries in the sixth, and has children with in
the sixth and eighth.
</item 42>

<item 43>
Susan Banks
Susan Banks Eileen Davidson as Susan Banks Days of Our Lives character Portrayed by Eileen Davidson (1996 -- 98, 2014 -- 17) Brynn Thayer (2011) Stacy Haiduk
(2018 --) Duration 1996 -- 98 2011 2014 2017 -- First appearance November 4, 1996 (1996 - 11 - 04) Created by James E. Reilly Introduced by Ken Corday and Tom
Langan (1996) Ken Corday, Lisa de Cazotte and Greg Meng (2014) Ken Corday, Albert Alarr and Greg Meng (2017 -- 18) Classification Present; regular Profile Other
names Susan Delilah Banks Kristen Blake Susan Crumb show Family Siblings Sister Mary Moira Banks Thomas Banks Penelope Kent Spouse John Black (1997) Edmund
Crumb (1998 --?) Sons EJ DiMera Grandchildren Johnny DiMera Sydney DiMera
</item 43>

<item 44>
Twenty Vicodin
"Twenty Vicodin" is the eighth season premiere episode of the American television medical drama series "House" and the 156th overall episode of the series. It
aired on Fox on October 3, 2011. The episode introduces a new regular cast member to the series, Odette Annable, who plays Dr. Jessica Adams. Jaleel White, who
played Steve Urkel on the ABC show "Family Matters", makes a guest appearance in the episode. In the episode, the storyline picks up eleven months after the
season seventh finale with House in prison.
</item 44>

<item 45>
Meg Griffin
Meg Griffin Family Guy character First appearance 1998 Pilot Pitch of Family Guy (Early version) ``Death Has a Shadow ''(Official version) Created by Seth
MacFarlane Voiced by Lacey Chabert (1999 -- 2000, 2011, 2012) Mila Kunis (1999 -- present) Tara Strong (singing voice) Information Occupation High school
student Family Peter Griffin (father) Lois Griffin (mother) Chris Griffin (brother) Stewie Griffin (brother) Brian Griffin (dog) Spouse (s) Dr. Michael Milano
(ex-fiancé) Nationality American
</item 45>

<item 46>
How I Met Your Mother
The series concerns the adventures of Ted Mosby (played by Josh Radnor) narrating the story of how he met the mother of his children. The story goes into a
flashback and starts in 2005 with a 27-year-old Ted Mosby living in New York City and working as an architect; the narrative deals primarily with his best
friends, including the long-lasting couple Marshall Eriksen (Jason Segel) and Lily Aldrin (Alyson Hannigan), womanizing-playboy Barney Stinson (Neil Patrick
Harris), and news reporter Robin Scherbatsky (Cobie Smulders). The lives of all characters are entwined in each others. The series explores many storylines,
including a "will they or won't they" relationship between Robin and each of the two single male friends, Marshall and Lily's relationship, and the ups and
downs of the characters' careers.
</item 46>

<item 47>
Take Your Daughter to Work Day (The Office)
Stanley angrily reprimands a confused Ryan for his ``motives '', which Ryan later described as`` one of the most frightening experiences'' of his life.
</item 47>

<item 48>
Ann Perkins
Ann Perkins Parks and Recreation character First appearance ``Pilot ''Last appearance`` Ann and Chris'' (regular) ``One Last Ride ''(guest appearance) Portrayed
by Rashida Jones Information Occupation Nurse Health Department Public Relations Director of Pawnee, Indiana Spouse (s) Chris Traeger Children Oliver Perkins -
Traeger Leslie Perkins - Traeger
</item 48>

<item 49>
The One with Monica and Chandler's Wedding
``The One with Monica and Chandler's Wedding ''is a double length episode of the television sitcom Friends. It first aired on May 17, 2001 as the finale of
season seven. It is usually broadcast in a one - hour slot and presented on DVD as one complete episode, but when the episodes are split the two parts are
differentiated by the suffixes Part 1 and Part 2. For his guest appearance, Gary Oldman was nominated for the Primetime Emmy Award for Outstanding Guest Actor
in a Comedy Series.
</item 49>

<item 50>
List of How I Met Your Mother characters
Played by Britney Spears; appears in ``Ten Sessions ''and`` Everything Must Go''. Abby is Stella's receptionist. Very energetic and scatterbrained, she
developed an obsessive crush on Ted while he was pursuing Stella. Barney ended up sleeping with her. It was announced Spears would appear on the show in March
2008; most critics complimented her acting in ``Ten Sessions '', with Segel noting that she improvised a few`` really good'' lines. However, her scenes in
``Everything Must Go ''were described as`` rushed and awkward'', and her character as ``silly ''. An article in Bustle ranked her top in a list of guest stars
on How I Met Your Mother.
</item 50>

<item 51>
Pam Beesly
Jim and Pam marry early in the season, at Niagara Falls, during the highly anticipated, hour long episode, ``Niagara ''. The ending of the episode, in which
their co-workers dance down the aisle, is an imitation of a viral YouTube video -- JK Wedding Entrance Dance. Following the wedding, a multi-episode story arc
begins in which it is revealed that Michael hooked up with Pam's mother the night of the wedding. The two break up during`` Double Date'', an episode that ends
with Pam slapping Michael in response to his actions.
</item 51>

<item 52>
Pam Beesly
The ``will they or wo n't they ''tension between Jim and Pam is a strong storyline in the early episodes of The Office, encompassing much of Seasons 1 to 3. In
the opener of Season 4, the two characters are revealed to be dating, and as such, other character romances, such as the romance between fellow co-workers
Dwight Schrute and Angela Martin, begin to move more toward the forefront of episodes. In Season 6, Jim and Pam are married in the season's 4th and 5th episodes
(hour long), a feat considered noteworthy by many television critics, as bringing together the two lead love interests in a television series is often thought
to be a risky venture. Their child is born in the second half of the season, during another hour long,`` The Delivery''. Pam and Jim's second child is born
during season 8. In season 9, their marriage becomes strained when Jim takes up a second job in Philadelphia. They ultimately decide to leave Dunder Mifflin
together so Jim can pursue his dream job.
</item 52>

<item 53>
Alex Borstein
Alexandrea Borstein (born February 15, 1971) is an American actress, writer, producer, and comedian. She is best known for voicing the role of Lois Griffin on
the animated comedy series Family Guy (1999 -- present), for which she has been nominated for multiple Primetime Emmy Awards.
</item 53>

<item 54>
Temperance "Bones" Brennan
Brennan is best friends with her coworker, Angela, saying in the 6th - season premiere she loves Angela ``like a sister ''and is going to be an aunt to Hodgins'
and Angela's newborn child. It is revealed at the end of the season six finale`` The Change in the Game'' that Brennan is pregnant and the father is Booth.
</item 54>

<item 55>
Angela Martin
Angela Martin The Office character Angela Kinsey as Angela Martin. First appearance ``Pilot ''(2005) Last appearance`` Finale'' (2013) Created by Greg Daniels
Portrayed by Angela Kinsey Information Occupation Senior Accountant, Dunder Mifflin, Scranton Family Rachael Martin (sister, Rachael Harris) Spouse (s) Dwight
Schrute (2008, 2014 --) Robert Lipton (2011 -- 13) Children Philip Nationality American
</item 55>

<item 56>
Brittany Petros
Brittany Petros (born September 9, 1974) is an American actress, producer, and television personality. She first rose to fame as a cast member on the first
season of the reality-television competition "Big Brother" (2000), and has since gone on to appear as an actress in various roles. She has also done extensive
work in production and casting roles.
</item 56>

<item 57>
Pam Faris
Pam Faris is a former Democratic member of the Michigan House of Representatives and a former employee with the Genessee Circuit Court system. She is the wife
of former Lieutenant Governor John D. Cherry.
</item 57>

<item 58>
Pamela Boyd
Pamela Joan "Pam" Boyd-Petroski (born September 27, 1955 in Atlantic City, New Jersey) is an American former handball player who competed in the 1984 Summer
Olympics.
</item 58>

<item 59>
Lori Alan
Lori Alan is an American actress, comedian, and voice actress. She has played a long - running role as Pearl Krabs on the animated television series SpongeBob
SquarePants. She also voiced Diane Simmons on Family Guy, the Invisible Woman on The Fantastic Four, and The Boss in the Metal Gear video game series. Alan is
active with animal rescue and politics, and she currently lives in Los Angeles.
</item 59>

<item 60>
Amy Farrington
Amy Farrington (born September 20, 1966) is an American actress and model that is best known for her role as Stacey Devers on "The Michael Richards Show". She
was born in Boston, Massachusetts but raised in Garland, a suburb of Dallas, Texas. After attending a musical theatre conservatory program, she worked in local
and regional theatres before moving to Chicago. In Chicago, she performed at several theaters including The Bailwick Repertory, The Court Theatre and the
Steppenwolf Theatre. Twenty plays later, she moved to Los Angeles. Her first job was as a series regular in a pilot for NBC, followed by the series, "The
Michael Richards Show" (2000), for the same network. She then went on to star in pilots for several networks and guest-starred and recurred on numerous sitcoms
including "Will & Grace" (1998), "Just Shoot Me!" (1997), "Malcolm in the Middle" (2000), "Two and a Half Men" (2003), "The King of Queens" (1998) and "The New
Adventures of Old Christine" (2006). Young Sheldon (2018).
</item 60>

<item 61>
Peggy Olson
At the end of Season 1, which takes place just before Thanksgiving 1960, Peggy is promoted to Junior Copywriter, heading up the new Clearasil account. Just
after receiving the promotion, Peggy begins experiencing severe abdominal pain; she attributes it to a ``bad sandwich ''from the office cart and heads to St.
Mary's Hospital in Brooklyn. She is shocked and in denial when informed she's actually in labor. As she gets up to leave, she collapses, and the hospital staff
moves her into a hospital room in labor and delivery. She gives birth to a healthy baby boy, whom she refuses to hold or look at.
</item 61>

<item 62>
B-And-B
B-And-B was a British sitcom starring Bernard Braden, his wife Barbara Kelly and their daughter Kim Braden. It was written by Michael Pertwee, and aired for a
pilot and one series in 1968.
</item 62>

<item 63>
Heather Morgan
Heather Morgan is an American actress and comedian. She was a cast member and writer on "The Dana Carvey Show", writing and performing such notable skits as
Jenny and First Ladies as Dogs, the latter being called "one of the two or three funniest things on the show" by writer and producer Robert Smigel. Morgan
wrote, produced and starred in the movie "Bark!" which was nominated for a Grand Jury Prize at the 2002 Sundance Film Festival. She is an alum of The
Groundlings.
</item 63>

<item 64>
Yes/No (Glee)
``Yes / No ''is the tenth episode of the third season of the American musical television series Glee, and the fifty - fourth overall. Written by Brad Falchuk
and directed by Eric Stoltz, the episode aired on Fox in the United States on January 17, 2012. It contains the revelation of an elopement, and two marriage
proposals, including the proposal by Will Schuester (Matthew Morrison) to Emma Pillsbury (Jayma Mays).
</item 64>

<item 65>
Randy and Sharon Marsh
Randy Marsh and Sharon Marsh (née Kimble) are fictional characters in the animated television series "South Park". They are the most prominent set of parents on
the show and a middle-class married couple who raise their 10-year-old son Stan and 13-year-old daughter Shelly in the fictional town of South Park, Colorado.
Their first names are derived from the first names of series co-creator Trey Parker's parents, and Parker describes Randy as "the biggest dingbat in the entire
show". According to the season 16 episode "Reverse Cowgirl", the Marsh home address is 260 Avenidas de los Mexicanos.
</item 65>

<item 66>
Colleen Ballinger
Ballinger then purchased a new home in Encino, California. Ballinger met actor Erik Stocklin in 2016 when she cast him to play Miranda's love interest in Haters
Back Off. The couple began dating by early 2018 and confirmed the relationship publicly in June 2018. Later the same month, Ballinger announced that she and
Stocklin are engaged and expecting their first child.
</item 66>

<item 67>
List of 24 characters
Teri Bauer 24 character Leslie Hope as Teri Bauer First appearance Day 1 -- Episode 1 Last appearance Day 1 -- Episode 24 Portrayed by Leslie Hope Days
Information Spouse (s) Jack Bauer Children Kim Bauer
</item 67>

<item 68>
Earl Pomerantz
Earl Pomerantz (born February 4, 1945 in Toronto, Ontario, Canada) is best known for his work as a television script writer. Pomerantz created the network
television series "Major Dad", "Family Man" and "Best of the West", and wrote scripts for such shows as "The Mary Tyler Moore Show", "The Bob Newhart Show",
"Taxi", "Cheers", "Newhart", "The Cosby Show" and "Major Dad". He has won two Primetime Emmy Awards, a Writers Guild of America Award, the Humanitas Prize and a
CableACE Award.
</item 68>

<item 69>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 69>

<item 70>
Samira Wiley
Samira Wiley (born April 15, 1987) is an American actress and model. She is best known for playing Poussey Washington in the Netflix series Orange Is the New
Black and for playing Moira in the Hulu series The Handmaid's Tale. She was nominated for the Primetime Emmy Award for Outstanding Supporting Actress in a Drama
Series for the latter role.
</item 70>

<item 71>
Claudia Wells
Claudia Grace Wells (born July 5, 1966) is an American actress best known for her role as Jennifer Parker in the film Back to the Future (1985).
</item 71>

<item 72>
The Delivery (The Office)
Pam's breastfeeding does not go well, and though a male lactation consultant (Lee Kirk, Jenna Fischer's husband, and at that time Jenna's fiance) is summoned to
provide apparently successful coaching, Cecelia still fails to ``latch ''properly. Against the advice of the nurse, Jim and Pam opt to have Cecelia spend the
night with them instead of in the nursery, and they are kept up long hours tending to her. A sleep - deprived Pam accidentally nurses a baby that belongs to a
new mom (Melissa Rauch) in the same hospital room. As Jim and Pam get ready to leave the hospital, Pam manages to breast feed Cecelia while Jim gets the car
(which is littered with parking tickets, thanks to Michael parking the car in an ambulance only zone).
</item 72>

<item 73>
How I Met Your Mother
The series concerns the adventures of Ted Mosby (played by Josh Radnor) narrating the story of how he met the mother of his children. The story goes into a
flashback and starts in 2005 with a 27 - year - old Ted Mosby living in New York City and working as an architect; the narrative deals primarily with his best
friends, including the long - lasting couple Marshall Eriksen (Jason Segel) and Lily Aldrin (Alyson Hannigan), womanizing - playboy Barney Stinson (Neil Patrick
Harris), and news reporter Robin Scherbatsky (Cobie Smulders). The lives of all characters are entwined in each others. The series explores many storylines,
including a ``will they or wo n't they ''relationship between Robin and each of the two single male friends, Marshall and Lily's relationship, and the ups and
downs of the characters' careers.
</item 73>

<item 74>
Samira Wiley
Samira Wiley (born April 15, 1987) is an American actress and model. She is best known for playing Poussey Washington in the Netflix series Orange Is the New
Black and for playing Moira in the Hulu series The Handmaid's Tale, for which she was nominated for the Primetime Emmy Award for Outstanding Supporting Actress
in a Drama Series.
</item 74>

<item 75>
Mara Marini
Mara Marini is a Canadian actress best known for her role as Brandi Maxxxx in the NBC comedy series Parks and Recreation. She has performed in several
independent films and plays in the Los Angeles theater scene, as well as making other television appearances.
</item 75>

<item 76>
Pamela Adlon
Pamela Fionna Adlon (née Segall; born July 9, 1966) is an American actress, voice actress, screenwriter, producer, and director. Adlon voiced Bobby Hill on King
of the Hill, for which she won an Emmy Award, and the title character from the Pajama Sam video games. She is also known for playing Dolores in Grease 2 and
Ashley Spinelli on the animated series Recess, and for her appearances on Californication and Louie, on which she is also a consulting producer. Adlon currently
stars in and writes the FX comedy television series Better Things, which has won a Peabody Award, which she co-created with Louis C.K.
</item 76>

<item 77>
Rapture's Delight
"Rapture's Delight" is the ninth episode of the sixth season of the American animated television series "American Dad!". It originally aired on Fox in the
United States on December 13, 2009. This episode centers around Stan and Francine's life after the vast majority of the church, including Hayley and Steve, are
raptured. When Stan begins to blame Francine for not getting into heaven, Francine ends their relationship and befriends a man whom she later finds out to be
Jesus. Francine becomes his bride, leaving Stan behind to participate in the armageddon.
</item 77>

<item 78>
Pretty in Pink
Molly Ringwald as Andie Walsh Harry Dean Stanton as Jack Walsh Jon Cryer as Philip F. ``Duckie ''Dale Annie Potts as Iona James Spader as Steff McKee Andrew
McCarthy as Blane McDonough Kate Vernon as Benny Hanson Andrew Dice Clay as Bouncer Kristy Swanson as Duckette Alexa Kenin as Jena Hoeman Dweezil Zappa as Simon
Gina Gershon as Trombley
</item 78>

<item 79>
Ann Hampton Callaway
Ann Hampton Callaway (born May 30, 1958) is a jazz singer, songwriter, and actress. She wrote and sang the theme song for the TV series The Nanny.
</item 79>

<item 80>
How I Met Your Mother
How I Met Your Mother (often abbreviated to HIMYM) is an American sitcom that originally aired on CBS from September 19, 2005 to March 31, 2014. The series
follows the main character, Ted Mosby, and his group of friends in Manhattan. As a framing device, Ted, in the year 2030, recounts to his son and daughter the
events that led him to meet their mother.
</item 80>

<item 81>
Pam Beesly
Pam participates in an art show, but few people attend. Her co-worker, Oscar, brings his partner along who, not knowing that Pam is standing behind him,
criticizes her work by proclaiming that ``real art requires courage. ''Oscar then goes on to say that courage is n't one of Pam's strong points. Affected by
this statement, Pam tells the documentary crew that she is going to be more honest, culminating in a dramatic coal walk during the next - to - last episode of
the season,`` Beach Games'', and a seemingly sincere speech to Jim in front of the entire office about their relationship. Michael also comes to the art show
and reveals his erratically kind heart and loyalty by buying, framing and hanging Pam's drawing of the Dunder Mifflin building in the office. In the season
finale, ``The Job, ''she leaves a friendly note in Jim's briefcase and an old memento depicting the 'gold medal' yogurt lid from the Office Olympics, which he
sees during an interview for a job at Corporate in New York City.
</item 81>

<item 82>
Pam Beesly
Season three marks a turning point for Pam's character: she gains self - confidence and appears less passive and more self - assured as the season progresses.
In ``Gay Witch Hunt, ''the season's opener, it is revealed that Pam got cold feet before her wedding and did not marry Roy after all, and that Jim transferred
to a different Dunder Mifflin branch, in Stamford, shortly after Pam rejected him a second time, after their kiss. Pam moves into her own apartment, begins
taking art classes, a pursuit that Roy had previously dismissed as a waste of time, and buys a new car, a blue Toyota Yaris. Jim returns to Scranton later on as
a result of`` The Merger'', and brings along a female co-worker, Karen Filippelli, whom he begins dating. Jim and Pam appeared to have ended all communication
after Jim transfers to the Stamford branch (aside from an episode in which Jim accidentally calls Pam at the end of the work day), and their episodes together
following the branch merge are tense, despite both admitting to still harboring feelings for the other during the presence of the documentary cameras.
</item 82>

<item 83>
The Mother (How I Met Your Mother)
The story of how Ted met The Mother is the framing device behind the series; many facts about her are revealed throughout the series, including the fact that
Ted once unwittingly owned her umbrella before accidentally leaving it behind in her apartment. Ted and The Mother meet at the Farhampton train station
following Barney Stinson and Robin Scherbatsky's wedding; this scene is shown in ``Last Forever '', the series finale. The Mother's death from an unspecified
terminal illness in 2024, also revealed in the series finale, received a mixed reaction from fans.
</item 83>

<item 84>
The Mother (How I Met Your Mother)
Tracy McConnell (colloquial: ``The Mother '') is the title character from the CBS television sitcom How I Met Your Mother. The show, narrated by Future Ted,
tells the story of how Ted Mosby met The Mother. Tracy McConnell appears in 8 episodes from`` Lucky Penny'' to ``The Time Travelers ''as an unseen character;
she was first seen fully in`` Something New'' and was promoted to a main character in season 9. The Mother is played by Cristin Milioti.
</item 84>

<item 85>
Keeping Up with the Joneses (film)
Jeff Gaffney (Zach Galifianakis) works as a Human Resources professional at a Defense contractor company called MBI, based in Atlanta. He and his wife Karen
(Isla Fisher) live in a nice cul - de-sac with their two children, who are away at summer camp. They make the acquaintance of their two new neighbors, Tim (Jon
Hamm) and Natalie Jones (Gal Gadot). Tim is a travel writer whose hobbies include glassblowing, and Natalie is a social media consultant, cooking blogger and
philanthropist. They are both impossibly good - looking, accomplished and stylish, yet overly friendly with the Gaffneys.
</item 85>

<item 86>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom in season 3, Girlfriends' Guide to Bossing Up in season 4, and Girlfriends' Guide to
Ever After in season 5) is an American comedy-drama television series developed by Marti Noxon for the American cable network Bravo. Based on the "Girlfriends'
Guides" book series by Vicki Iovine, the series revolves around Abby McCarthy, a self-help author who finds solace in new friends and adventures as she faces an
impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett and Necar Zadegan co-star. Janeane Garofalo was part of the main cast for the
first seven episodes of season 1 before departing the cast. She was replaced in episode 8 with Alanna Ubach. Paul Adelstein co-starred as a main cast member for
the first two seasons, before being reduced to a recurring character for the third and fifth seasons. Retta recurred during the show's second season before
being promoted to the main cast at the start of season 3.
</item 86>

<item 87>
Jim Halpert
In ``The Merger '', Jim's and Pam's reunion is awkward. Pam is overjoyed, but Jim is clearly uncomfortable. He lets Pam know that he is seeing someone, and
gradually Karen is introduced as his girlfriend. As Jim settles back in at Scranton, he uses his promotion as an excuse to avoid his old interactions and pranks
with Pam, claiming that pulling pranks is not appropriate for his position. However, in time, Jim does return to his old ways, especially targeting Andy
Bernard, a Stamford transfer, and Dwight.
</item 87>

<item 88>
Pam Belluck
Pam Belluck, an American journalist and author, is a health and science writer for "The New York Times" and author of the acclaimed nonfiction book "Island
Practice," which is in development for a television series.
</item 88>

<item 89>
Tara Knowles
Tara Grace Knowles - Teller First appearance ``Pilot ''(2008) Last appearance`` A Mother's Work'' (2014) Created by Kurt Sutter Portrayed by Maggie Siff
Information Nickname (s) Doc Gender Female Occupation Attending Surgeon at St. Thomas Hospital Pediatric Surgery Neonatal Surgery Trauma Surgery Title M.D.
F.A.C.S. Spouse (s) Jax Teller Children Abel Teller Thomas Teller
</item 89>

<item 90>
This Is Us
Most episodes feature a storyline taking place in the present (2016 -- 2018, contemporaneous with airing) and a storyline taking place at a set time in the
past; but some episodes are set in one time period or use multiple flashback time periods. Flashbacks often focus on Jack and Rebecca c. 1980 both before and
after their babies' birth, or on the family when the Big Three are children (at least ages 8 -- 10) or adolescents; these scenes usually take place in
Pittsburgh, where the Big Three are born and raised. Various other time periods and locations have also served as settings. Recently, the show has flashed back
to follow the lives of newer characters, such as Randall's foster child, Deja. As adults, Kate lives in Los Angeles, Randall and his family are in New Jersey,
and Kevin relocates from Los Angeles to New York City.
</item 90>

<item 91>
Pam Beesly
In the Season 5 premiere, ``Weight Loss '', Pam begins her three - month course at the Pratt Institute. In this episode, Jim proposes in the pouring rain at a
rest stop, saying that he`` ca n't wait''. In ``Business Trip '', Pam learns that she is failing one of her classes and will have to remain in New York another
three months to retake it. Although Jim is supportive and tells her he will wait for her to come back`` the right way'', she ultimately makes the decision to
return home, saying that she realized she hated graphic design and missed Scranton. A deleted scene for the episode shows Jim looking through Pam's graphic
design projects, which he thinks are ``cool '', as well as a notebook filled with pencil sketches, which he finds a lot more impressive than her graphic design
projects, implying her talents lie in hand - drawn works. In`` Two Weeks'', Pam agrees to become Michael's first saleswoman in his not - yet - established
company, The Michael Scott Paper Co., as a supportive Jim looks on.
</item 91>

<item 92>
Sally Struthers
Sally Anne Struthers (born July 28, 1947) is an American actress, spokeswoman and activist. She played the roles of Gloria Stivic, the daughter of Archie and
Edith Bunker (played by Carroll O'Connor and Jean Stapleton) on All in the Family, for which she won two Emmy awards, and Babette on Gilmore Girls. She was the
voice of Charlene Sinclair on the ABC sitcom Dinosaurs and Rebecca Cunningham on the Disney animated series TaleSpin.
</item 92>

<item 93>
Pam Beesly
While he is asked how he`` would function here in New York'', Jim is shown to have his mind back in Scranton, still distracted by the thought of Pam. Jim
withdraws his name from consideration and drives back to the office, where he interrupts a talking head Pam is doing for the documentary crew by asking her out
for dinner. She happily accepts, visibly moved, abandoning a train of thought about how she would be fine if Jim got the job and never came back to Scranton.
Karen quits soon after, becoming the regional manager at Dunder Mifflin's Utica branch.
</item 93>

<item 94>
List of How I Met Your Mother characters
Played by Wayne Brady, James is Barney's gay African - American half - brother; they are very alike and act as each other's ``wingmen ''. This changes when
James meets Tom, his future husband. Barney tries to stop his brother from marrying but changes his mind when he learns that they are adopting a baby. James
marries Tom and they have a son named Eli. In the season 6 episode`` Cleaning House,'' James finds out his father is Sam Gibbs after he and Barney discover an
unsent letter that their mother Loretta addressed to him. At the end of ``The Rebound Girl '', it is revealed that James and Tom have adopted an infant daughter
named Sadie. In`` Coming Back'', James announces that he is getting a divorce after Tom discovered him cheating. Robin wins James' wedding ring in ``The Poker
Game ''and refuses to give it back because James has been saying that she and Barney should not get married. Barney initially stands by his brother, but then
realizes that James' selfishness is what caused his own marriage to fail.
</item 94>

<item 95>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 95>

<item 96>
Alex Borstein
Alexandrea Borstein (born February 15, 1971) is an American actress, writer, producer, and comedian. She is known for voicing the role of Lois Griffin on the
animated comedy series Family Guy (1999 -- present), for which she has been nominated for multiple Primetime Emmy Awards.
</item 96>

<item 97>
Julie (TV series)
Julie is an American sitcom starring Julie Andrews which aired on ABC from May 30 to July 4, 1992. Blake Edwards, then Andrews' husband, was the director and
executive producer of the series.
</item 97>

<item 98>
Wednesday Addams
In Addams' cartoons, which first appeared in The New Yorker, Wednesday and other members of the family had no names. When the characters were adapted to the
1964 television series, Charles Addams gave her the name ``Wednesday '', based on the well - known nursery rhyme line,`` Wednesday's child is full of woe''. She
is the sister of Pugsley Addams (and, in the movie Addams Family Values, also the sister of Pubert Addams), and she is the only daughter of Gomez and Morticia
Addams.
</item 98>
=== END ITEM id=7af3b4c3b5652c59 ===

=== ITEM id=6d57ec53bedba346 ===
Gold sentences and facts:
Sentence 0: After one of his brothers was attacked by an anti-semitic mob, the family decided to immigrate to the United States. Robinson arrived in New York City on February 21, 1904. "At Ellis Island I was born again", he wrote. "Life for me began when I was 10 years old." He grew up on the Lower East Side, had his Bar Mitzvah at First Roumanian-American Congregation, and attended Townsend Harris High School and then the City College of New York, planning to become a criminal attorney. An interest in acting and performing in front of people led to him winning an American Academy of Dramatic Arts scholarship, after which he changed his name to "Edward G. Robinson" (the G. standing for his original surname).
  Fact 0.0: After one of his brothers was attacked by an anti-semitic mob, the family decided to immigrate to the United States.
  Fact 0.1: Robinson arrived in New York City on February 21, 1904.
  Fact 0.2: Robinson wrote 'At Ellis Island I was born again'.
  Fact 0.3: Robinson wrote 'Life for me began when I was 10 years old.'
  Fact 0.4: Robinson grew up on the Lower East Side.
  Fact 0.5: Robinson had his Bar Mitzvah at First Roumanian-American Congregation.
  Fact 0.6: Robinson attended Townsend Harris High School.
  Fact 0.7: Robinson attended the City College of New York.
  Fact 0.8: Robinson planned to become a criminal attorney.
  Fact 0.9: An interest in acting and performing in front of people led Robinson to win an American Academy of Dramatic Arts scholarship.
  Fact 0.10: After winning the scholarship, Robinson changed his name to 'Edward G. Robinson'.
  Fact 0.11: The G. in 'Edward G. Robinson' stands for Robinson's original surname.
Sentence 1: The Woman in the Window is a 1944 American film noir directed by Fritz Lang and starring Edward G. Robinson, Joan Bennett, Raymond Massey, and Dan Duryea. It tells the story of psychology professor Richard Wanley (Edward G. Robinson) who meets and becomes enamored with a young femme fatale.
  Fact 1.0: The Woman in the Window is a 1944 American film noir.
  Fact 1.1: The Woman in the Window was directed by Fritz Lang.
  Fact 1.2: The Woman in the Window stars Edward G. Robinson, Joan Bennett, Raymond Massey, and Dan Duryea.
  Fact 1.3: The Woman in the Window tells the story of psychology professor Richard Wanley.
  Fact 1.4: Richard Wanley is played by Edward G. Robinson in The Woman in the Window.
  Fact 1.5: Richard Wanley meets a young femme fatale in The Woman in the Window.
  Fact 1.6: Richard Wanley becomes enamored with the young femme fatale.

Retrieved items:
<item 1>
Livia Millhagen
Millhagen was born in Stockholm and studied at Malmö Theatre Academy 1995–99. In 1997 she appeared at the Royal Dramatic Theatre in August Strindberg's
"Fadren", directed by Staffan Valdemar Holm, and she is a regular cast member at that theatre.
</item 1>

<item 2>
The Woman in the Window
The Woman in the Window is a 1944 American film noir directed by Fritz Lang and starring Edward G. Robinson, Joan Bennett, Raymond Massey, and Dan Duryea. It
tells the story of psychology professor Richard Wanley (Edward G. Robinson) who meets and becomes enamored with a young femme fatale.
</item 2>

<item 3>
Karen Sillas
The daughter of a Greek father and a Swedish mother, Sillas was born in Brooklyn and graduated from the Acting Conservatory of the State University of New York
at Purchase (SUNY Purchase).
</item 3>

<item 4>
Bodil Udsen
She was a student at the Rysensteen Gymnasium in Copenhagen in 1944 and entered film in 1955. She also worked extensively in Danish theatre and appeared in the
Danish TV series Huset på Christianshavn as Emma from 1970 to 1977.
</item 4>

<item 5>
Graph query row:
work: The Woman in the Window
actor: Edward G. Robinson
role: None
affiliation_type: MEMBER_OF
education_or_workplace: Townsend Harris High School
</item 5>

<item 6>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardener, in the Netflix
Original Series Atypical.
</item 6>

<item 7>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 7>

<item 8>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardner, in the Netflix
Original Series Atypical.
</item 8>

<item 9>
Graph query row:
work: The Woman in the Window
actor: Edward G. Robinson
role: None
affiliation_type: MEMBER_OF
education_or_workplace: City College of New York
</item 9>

<item 10>
Jill Bauman
Jill Bauman got her Bachelor of Arts from Adelphi University. She did her Graduate work at Adelphi University and Queens College. She is a Life Member of the
Art Students League of New York.
</item 10>
=== END ITEM id=6d57ec53bedba346 ===
