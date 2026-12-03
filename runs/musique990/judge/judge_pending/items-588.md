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

=== ITEM id=f6e6aa5f3bdd4679 ===
Gold sentences and facts:
Sentence 0: Smallville is an American television series developed by writer-producers Alfred Gough and Miles Millar, based on the DC Comics character Superman created by Jerry Siegel and Joe Shuster. The series, initially broadcast by The WB, premiered on October 16, 2001. After "Smallville"s fifth season, The WB and UPN merged to form The CW, the series' later United States broadcaster. "Smallville", which ended its tenth and final season on May 13, 2011, follows Clark Kent (Tom Welling) in the fictional town of Smallville, Kansas, before he becomes known as Superman. The first four seasons focus on Clark and his friends in high school. After season five "Smallville" ventures into adult settings, eventually focusing on his career at the "Daily Planet" and introducing other DC comic-book superheroes and villains.
  Fact 0.0: Smallville is an American television series.
  Fact 0.1: Smallville is developed by writer-producers Alfred Gough and Miles Millar.
  Fact 0.2: Smallville is based on the DC Comics character Superman.
  Fact 0.3: Superman was created by Jerry Siegel and Joe Shuster.
  Fact 0.4: Smallville was initially broadcast by The WB.
  Fact 0.5: Smallville premiered on October 16, 2001.
  Fact 0.6: The WB and UPN merged to form The CW after Smallville's fifth season.
  Fact 0.7: The CW is the later United States broadcaster of Smallville.
  Fact 0.8: Smallville ended its tenth and final season on May 13, 2011.
  Fact 0.9: Smallville follows Clark Kent (Tom Welling) in the fictional town of Smallville, Kansas, before he becomes known as Superman.
  Fact 0.10: The first four seasons of Smallville focus on Clark and his friends in high school.
  Fact 0.11: After season five, Smallville ventures into adult settings.
  Fact 0.12: After season five, Smallville eventually focuses on Clark's career at the Daily Planet.
  Fact 0.13: After season five, Smallville introduces other DC comic-book superheroes and villains.
Sentence 1: "Finale" is the title of the two-episode series finale of the superhero television series "Smallville". The episodes are the 21st and 22nd of the 10th season, and the 216th and 217th episodes overall. The finale originally aired on The CW in the United States on May 13, 2011. The first half was written by Al Septien and Turi Meyer, and directed by Kevin G. Fair, and the second half was written by Kelly Souders and Brian Peterson, and directed by Greg Beeman.
  Fact 1.0: 'Finale' is the title of the two-episode series finale of the superhero television series 'Smallville'.
  Fact 1.1: The Finale episodes are the 21st and 22nd of the 10th season of Smallville.
  Fact 1.2: The Finale episodes are the 216th and 217th episodes of Smallville overall.
  Fact 1.3: The Finale originally aired on The CW in the United States on May 13, 2011.
  Fact 1.4: The first half of the Finale was written by Al Septien and Turi Meyer.
  Fact 1.5: The first half of the Finale was directed by Kevin G. Fair.
  Fact 1.6: The second half of the Finale was written by Kelly Souders and Brian Peterson.
  Fact 1.7: The second half of the Finale was directed by Greg Beeman.

Retrieved items:
<item 1>
The Rain (TV series)
When a virus that is carried by rainfall wipes out almost all humans in Scandinavia, Danish siblings Simone and Rasmus take shelter in a bunker. Six years
later, they emerge to search for their father, a scientist who left them in the bunker but never returned. Along the way they join a group of young survivors
and together they travel across Denmark and Sweden, searching for a safe place, and for the siblings' father, who may be able to provide the answers and the
cure.
</item 1>

<item 2>
The Office (American TV series)
Jim and Pam marry and have a baby named Cecelia Marie Halpert. Meanwhile, Andy and Erin develop mutual interest in one another, but find their inherent
awkwardness inhibits his attempts to ask her out on a date. Rumors of bankruptcy begin to surround Dunder Mifflin, and by Christmas, Wallace announces to the
branch that Dunder Mifflin has accepted a buyout from Sabre Corporation, a printer company. While Wallace and other executives are let go, the Scranton office
survives due to its relative success within the company, and Michael Scott is now the highest level employee at Dunder Mifflin.  In the season finale, Dwight
buys the office park. Michael agrees to make an announcement to the press regarding a case of faulty printers. When Jo Bennet, Sabre CEO, asks how she can repay
him, Michael responds that she could bring Holly back to the Scranton branch.
</item 2>

<item 3>
Twenty Vicodin
"Twenty Vicodin" is the eighth season premiere episode of the American television medical drama series "House" and the 156th overall episode of the series. It
aired on Fox on October 3, 2011. The episode introduces a new regular cast member to the series, Odette Annable, who plays Dr. Jessica Adams. Jaleel White, who
played Steve Urkel on the ABC show "Family Matters", makes a guest appearance in the episode. In the episode, the storyline picks up eleven months after the
season seventh finale with House in prison.
</item 3>

<item 4>
The Tea Ladies
The series was produced by the same company that at the time was producing Australian versions of UK comedy shows "Father, Dear Father" and "Doctor in the
House". The producer of these programs, William G. Stewart, had earlier produced a pilot episode for a UK situation comedy series based on a group of tea ladies
and resurrected the concept as "The Tea Ladies" in Australia.
</item 4>

<item 5>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom in season 3, Girlfriends' Guide to Bossing Up in season 4, and Girlfriends' Guide to
Ever After in season 5) is an American comedy-drama television series developed by Marti Noxon for the American cable network Bravo. Based on the "Girlfriends'
Guides" book series by Vicki Iovine, the series revolves around Abby McCarthy, a self-help author who finds solace in new friends and adventures as she faces an
impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett and Necar Zadegan co-star. Janeane Garofalo was part of the main cast for the
first seven episodes of season 1 before departing the cast. She was replaced in episode 8 with Alanna Ubach. Paul Adelstein co-starred as a main cast member for
the first two seasons, before being reduced to a recurring character for the third and fifth seasons. Retta recurred during the show's second season before
being promoted to the main cast at the start of season 3.
</item 5>

<item 6>
The Final Testament of the Holy Bible
The Final Testament of the Holy Bible is a novel written by James Frey, published by Gagosian Gallery in 2011. The book is published in the UK by John Murray
with the shortened title "The Final Testament".
</item 6>

<item 7>
Lost (TV series)
For example, scenes set in a Sydney Airport were filmed at the Hawaii Convention Center, while a World War II-era bunker was used as both an Iraqi Republican
Guard installation and a Dharma Initiative research station. Scenes set in Germany during the winter were filmed at the Bernice P. Bishop Museum, with crushed
ice scattered everywhere to create snow and Russian storeshop and automobile signs on the street. Several scenes in the Season 3 finale, "Through the Looking
Glass", were shot in Los Angeles, including a hospital set borrowed from Grey's Anatomy. Two scenes during season four were filmed in London because Alan Dale,
who portrays Widmore, was at the time performing in the musical Spamalot and was unable to travel to Hawaii. Extensive archives of filming locations are tracked
at a repository at the Lost Virtual Tour.
</item 7>

<item 8>
Meditations in an Emergency
In the season's first episode, ``For Those Who Think Young, ''the book is read by an unknown character in a bar and later by the show's main character, Don
Draper. At the conclusion of the episode, a passage from the fourth section of the poem`` Mayakovsky'' is read as Draper inscribes the book to a then - unknown
recipient with the message, ``Made me think of you - D '', and subsequently places the book in an envelope and drops it in the mailbox. In the season's 12th
episode,`` The Mountain King'', Draper, visiting California on business, visits Anna Draper and finds the book he sent on her bookshelf -- revealing that she
was the previously unknown recipient. Episode 13, ``Meditations in an Emergency '', is set at the time of the Cuban Missile Crisis and takes its title directly
from O'Hara's book.
</item 8>

<item 9>
Perfect Strangers (TV series)
The start of season 3 in fall 1987 found Larry and Balki in a new, larger apartment where Balki had his own room instead of sleeping on a fold - out sofa.
External shots clearly depict a new apartment building. According to season 6, episode 13, Larry and Balki's address is 711 Coldwell Street, Apt # 209, Chicago,
Illinois. The characters never made reference to the move, and Jennifer and Mary Anne were still co-tenants in the new surroundings.
</item 9>

<item 10>
A Touch of Frost
A Touch of Frost is a television detective series produced by Yorkshire Television (later ITV Studios) for ITV from 6 December 1992 until 5 April 2010,
initially based on the Frost novels by R.D. Wingfield. Writing credit for the three episodes in the first 1992 series went to Richard Harris.
</item 10>

<item 11>
Melissa & Joey
Melissa & Joey Genre Sitcom Created by David Kendall Bob Young Starring Melissa Joan Hart Joey Lawrence Taylor Spreitler Nick Robinson Theme music composer Joey
Lawrence & Matthew Gerrard Opening theme ``Stuck With Me '', performed by Joey Lawrence Composer (s) Danny Lux Michael Reola Country of origin United States
Original language (s) English No. of seasons No. of episodes 104 (list of episodes) Production Executive producer (s) David Kendall Bob Young Melissa Joan Hart
Joey Lawrence Paula Hart John Ziffren Seth Kurland Producer (s) Ken Ornstein Sarah Jane Cunningham Suzie V. Freeman David Hartle Brenda Hsueh Camera setup
Multi-camera Running time 22 minutes Production company (s) Hartbreak Films JL Veritas ABC Family Original Productions Distributor Disney -- ABC Domestic
Television Release Original network ABC Family Picture format HDTV 1080i Audio format Dolby Digital 5.1 Original release August 17, 2010 (2010 - 08 - 17) --
August 5, 2015 (2015 - 08 - 05) External links Official website freeform.go.com/shows/melissa-joey
</item 11>

<item 12>
MacGruder and Loud
This was one of the few failures from Aaron Spelling's production company in its history, since it was picked by ABC to debut right after the Super Bowl in 1985
and was heavily promoted during the game. The promotion resulted in high ratings at first, but the series was cancelled three months into its run, after ranking
40th out of 104 programs that aired that season with an average 15.76 household rating, according to TVTango.com. The ratings decline was blamed on ABC's
repeated changing of the show's timeslot before settling on Monday nights at 10:00 p.m., known as "the graveyard slot."
</item 12>

<item 13>
Dan Fitzsimons
Dan Fitzsimons (born February 26, 1969) is an American screenwriter who has written a miniseries and two television movies. He co-wrote the miniseries
"Blackout" (2012) and wrote the TV movie "Desolation Canyon" (2006). He received the story credit for "Ring of Death" (2008) and was an associate producer for
the horror film "The Season" (2008) which was an official selection at Screamfest 2008. Raised in Janesville, Wisconsin, Fitzsimons attended Joseph A. Craig
High School.
</item 13>

<item 14>
The Invitations
"The Invitations" is the 22nd and final episode of the seventh season of "Seinfeld" and the 134th overall episode. It originally aired on May 16, 1996, and is
notable as being the last episode written by co-creator Larry David before he left the series at the end of this season. He did return, however, to write the
series finale in 1998. This episode was directed by Andy Ackerman.
</item 14>

<item 15>
Father Brown (2013 TV series)
Father Brown Genre Detective Based on Father Brown short stories by G.K. Chesterton Developed by Rachel Flowerday Tahsin Guner Starring Mark Williams Sorcha
Cusack Hugo Speer Tom Chambers Nancy Carroll Alex Price Jack Deam John Burton Emer Kenny Theme music composer Debbie Wiseman Opening theme 'Father Brown Theme'
Country of origin United Kingdom Original language (s) English No. of series 6 (seventh commissioned) No. of episodes 70 (list of episodes) Production Executive
producer (s) Will Trotter John Yorke Producer (s) Ceri Meyrick Caroline Slater Cinematography Stuart Biddlecombe Running time 45 -- 50 minutes Production
company (s) BBC Productions Release Original network BBC One (2013 -- present) BBC One HD (2013 -- present) Picture format HDTV 1080i Audio format Stereo
Original release 14 January 2013 (2013 - 01 - 14) -- present External links Website
</item 15>

<item 16>
Lay Down Your Burdens
"Lay Down Your Burdens" is the two-part second-season finale of the reimagined "Battlestar Galactica" television series. Part 1 aired originally on the Sci Fi
Channel on March 3, 2006; Part 2 aired on March 10, 2006 as a 90-minute special.
</item 16>

<item 17>
List of 24 characters
Teri Bauer 24 character Leslie Hope as Teri Bauer First appearance Day 1 -- Episode 1 Last appearance Day 1 -- Episode 24 Portrayed by Leslie Hope Days
Information Spouse (s) Jack Bauer Children Kim Bauer
</item 17>

<item 18>
Gavin & Stacey
The show was produced by Baby Cow Productions for BBC Wales. It ran for a total of 20 episodes; these were broadcast from 13 May 2007 to 1 January 2010,
comprising three series and two Christmas specials. Initially, the series was shown on BBC Three, but a growing following meant that it was subsequently moved
to BBC Two, and finally BBC One. The last episodes of the final series formed a significant part of the prime time BBC seasonal programming, and were broadcast
on Christmas Day 2009 and New Year's Day 2010.
</item 18>

<item 19>
The Challenge (TV series)
Later on, however, the series began using hosts: Eric Nies and Mark Long co-hosted a season, and Jonny Moseley and Dave Mirra hosted various seasons before T.J.
Lavin became the show's regular host by the 11th season.
</item 19>

<item 20>
Whose Line Is It Anyway? (American TV series)
Whose Line Is It Anyway? Genre Comedy Created by Dan Patterson Mark Leveson Presented by Drew Carey Aisha Tyler Starring Ryan Stiles Colin Mochrie Wayne Brady
Country of origin United States Original language (s) English No. of seasons 14 No. of episodes 314 (list of episodes) Production Running time 22 minutes
Production company (s) Hat Trick Productions Warner Bros. Television Angst Productions Warner Horizon Television Release Original network ABC (1998 -- 2004) ABC
Family (2005 -- 2007) The CW (2013 --) Picture format 4: 3 (ABC) HDTV 1080i (The CW) Original release August 5, 1998 (1998 - 08 - 05) -- present Chronology
Related shows Whose Line Is It Anyway? (UK TV series) External links Website
</item 20>

<item 21>
One Tree Hill (season 3)
The aftermath of the school shooting and the death of Jimmy Edwards force everyone in Tree Hill to examine their lives. Nathan reassesses his relationship with
Haley, while Brooke and Rachel join forces to heal the student body. Dan must deal with the ramifications of killing Keith. Lucas and Peyton consider the
implications of their kiss in the library.
</item 21>

<item 22>
How I Met Your Mother
The series concerns the adventures of Ted Mosby (played by Josh Radnor) narrating the story of how he met the mother of his children. The story goes into a
flashback and starts in 2005 with a 27-year-old Ted Mosby living in New York City and working as an architect; the narrative deals primarily with his best
friends, including the long-lasting couple Marshall Eriksen (Jason Segel) and Lily Aldrin (Alyson Hannigan), womanizing-playboy Barney Stinson (Neil Patrick
Harris), and news reporter Robin Scherbatsky (Cobie Smulders). The lives of all characters are entwined in each others. The series explores many storylines,
including a "will they or won't they" relationship between Robin and each of the two single male friends, Marshall and Lily's relationship, and the ups and
downs of the characters' careers.
</item 22>

<item 23>
Shades of Blue (TV series)
In March 2017, the series was renewed for a third season. NBC later announced in April 2018 that this would be the final season, and that it would consist of 10
episodes. The third and final season premiered on June 17, 2018, and the series finale aired on August 19, 2018.
</item 23>

<item 24>
It's Garry Shandling's Show
The series' theme song was ``This is the Theme to Garry's Show '', sung by Los Angeles musician Bill Lynch. The song's lyrics are self - referential, explaining
how the song came to be (`` Garry called me up and asked if I would write his theme song'') and asking what the listener thinks of it.
</item 24>

<item 25>
List of Star Trek composers and music
Composer Movie score Series theme Incidental music Paul Baillargeon Deep Space Nine, Voyager, Enterprise David Bell Deep Space Nine, Voyager, Enterprise Velton
Ray Bunch Enterprise Jay Chattaway The Next Generation, Deep Space Nine, Voyager, Enterprise Alexander Courage Star Trek: The Original Series The Original
Series George Duning The Original Series Cliff Eidelman Star Trek VI: The Undiscovered Country Gerald Fried The Original Series, including the famous ``Star
Trek fight music ''introduced in the episode`` Amok Time'' Michael Giacchino Star Trek Star Trek Into Darkness Star Trek Beyond Jerry Goldsmith Star Trek: The
Motion Picture Star Trek V: The Final Frontier Star Trek: First Contact (with son Joel) Star Trek: Insurrection Star Trek: Nemesis The Next Generation Voyager
James Horner Star Trek II: The Wrath of Khan Star Trek III: The Search for Spock Ron Jones The Next Generation Sol Kaplan The Original Series, including the
well - regarded score for the episode ``The Doomsday Machine ''.
</item 25>

<item 26>
Dreamscaperers
"Dreamscaperers" is the nineteenth episode of the first season in the animated series "Gravity Falls". The episode is the first of the two-part season finale,
the second being "Gideon Rises". It was first broadcast on July 12, 2013, on the Disney Channel. It was written by series creator Alex Hirsch, alongside Matt
Chapman and Tim McKeon, and directed by Joe Pitt and John Aoshima. It marks the first appearance of Bill Cipher.
</item 26>

<item 27>
Suits (American TV series)
Suits is an American legal drama television series created and written by Aaron Korsh. The series premiered on June 23, 2011, on the cable network USA, and is
produced by Universal Cable. Suits is set at a fictional law firm in New York City. The focal point of the show follows talented college dropout Mike Ross
(Patrick J. Adams), who initially works as a law associate for Harvey Specter (Gabriel Macht), despite never actually attending law school. The show focuses on
Harvey and Mike managing to close cases while maintaining Mike's secret.
</item 27>

<item 28>
The Handmaid's Tale (TV series)
The Handmaid's Tale Genre Drama Dystopian fiction Created by Bruce Miller Based on The Handmaid's Tale by Margaret Atwood Starring Elisabeth Moss Joseph Fiennes
Yvonne Strahovski Alexis Bledel Madeline Brewer Ann Dowd O.T. Fagbenle Max Minghella Samira Wiley Composer (s) Adam Taylor Country of origin United States
Original language (s) English No. of seasons No. of episodes 10 (list of episodes) Production Executive producer (s) Bruce Miller Warren Littlefield Reed Morano
Daniel Wilson Fran Sears Ilene Chaiken Producer (s) Margaret Atwood Elisabeth Moss Location (s) Toronto, Ontario Hamilton, Ontario Cambridge, Ontario Running
time 47 -- 60 minutes Production company (s) Daniel Wilson Productions, Inc. The Littlefield Company White Oak Pictures MGM Television Hulu Originals Release
Original network Hulu Original release April 26, 2017 (2017 - 04 - 26) -- present External links Website www.hulu.com/the-handmaids-tale
</item 28>

<item 29>
That Was Then
That Was Then is an American drama series that was broadcast on ABC in 2002. It was cancelled after only two episodes had aired.
</item 29>

<item 30>
Seven Seconds (TV series)
Seven Seconds is an American crime drama web television series that follows the people involved in investigating the death of a young black boy and the boy's
family as they reel after the loss. Veena Sud is the series' creator and executive producer / showrunner, and Gavin O'Connor is the director and executive
producer. The series, produced by Fox 21 Television Studios, is based on the Russian movie The Major (2013), written and directed by Yuri Bykov. The first
season, consisting of 10 episodes, was released on Netflix on February 23, 2018.
</item 30>

<item 31>
Alive and Schticking
"Alive and Schticking" is the season premiere of the American television series "Will & Grace"s eighth season. It was written by Bill Wrubel and directed by
series producer James Burrows. The episode was broadcast live on NBC in the United States on September 29, 2005, and was performed twice by the actors that
evening for the East and West coasts. Alec Baldwin guest starred in "Alive and Schticking" and received an Emmy Award nomination for his performance.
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
Walt Disney anthology television series
The original version of the series premiered on ABC on Wednesday, October 27, 1954. The show was broadcast weekly on one of the Big Three television networks
until 1990, a 36 - year span with only a two - year hiatus from 1984 until 1985. The series was broadcast on Sunday for 25 of those years. From 1991 until 1997,
the series aired infrequently.
</item 33>

<item 34>
Hannah Banana
``Hannah Banana ''was written by series regular Cherry Chevapravatdumrong and directed by John Holmquist, before the conclusion of the eighth production season.
Commenting on the original development of the episode, series creator and executive producer Seth MacFarlane stated,`` (The episode) was the result of our
ongoing desire to let the series stagnate, and kind of evolve things that may have run their course. There's only so many times you can do the Evil Monkey
jumping out of that closet, before the joke gets old, and I think often times there's a fear to mess with what works, and change things permanently. (...) We
literally retired the Evil Monkey in this episode, and got a great episode out of it, which was worth it, and kind of evolved the series in a way.'' Singer and
actress Candace Marie provided the voice of Miley Cyrus. Marie received the role when her producer alerted her of the audition, and she eventually received a
call from the Family Guy casting director a month later. Even though the episode mocked Cyrus, Marie did not think she would upset any of Cyrus' fans.
</item 34>

<item 35>
Gemini Division
Gemini Division is an American science fiction series of five- to seven-minute long episodes created by Electric Farm Entertainment which went into production
in March 2008. Based on an original story by Brent Friedman the online series was developed by Joshua Stern. The show currently airs on NBC.com as part of their
online content lineup. The series began August 18, 2008. The series stars Rosario Dawson, who worked with Electric Farm Entertainment on the Webby nominated
cult internet series "Afterworld". J Alex Reed and Duane Loose will be showrunners, while Brent Friedman and Stan Rowgow serve as executive producers. The
writing staff includes Brent Friedman, Andy Black, Lawrence Frank, and Jacqui Zambrano. Stan Rogow is also credited as Director and is presumed to direct a
number of the episodes with the rest being directed by Neal Israel. Web content development is being managed by producers Ben Raab and Deric Hugues web content
producers.
</item 35>

<item 36>
Silver Spoons
Silver Spoons is an American sitcom that aired on NBC from September 25, 1982 to May 11, 1986, and in first-run syndication from September 15, 1986 to March 4,
1987. The series was produced by Embassy Television for the first four seasons, until Embassy Communications moved the series to syndication.
</item 36>

<item 37>
The Wire
The Wire Intertitle from season 2 Genre Crime drama Serial drama Created by David Simon Starring see List of The Wire characters Theme music composer Tom Waits
Opening theme ``Way Down in the Hole ''by The Blind Boys of Alabama (season 1) Tom Waits (season 2) The Neville Brothers (season 3) DoMaJe (season 4) Steve
Earle (season 5) Ending theme`` The Fall'' by Blake Leyh Country of origin United States Original language (s) English No. of seasons 5 No. of episodes 60 (list
of episodes) Production Executive producer (s) David Simon Robert F. Colesberry Nina Kostroff Noble Producer (s) Karen L. Thorson Ed Burns Joe Chappelle George
Pelecanos Eric Overmyer Location (s) Baltimore, Maryland Camera setup Single - camera Running time 55 -- 60 minutes 93 minutes (series finale) Production
company (s) Blown Deadline Productions HBO Distributor Warner Bros.
</item 37>

<item 38>
The Suite Life on Deck
The show's theme song, ``Livin 'the Suite Life, ''was written by John Adair and Steve Hampton (who also wrote the themes for fellow Disney Channel series The
Suite Life of Zack & Cody, Phil of the Future, and Wizards of Waverly Place, as well as the theme for the ABC Kids series Power Rangers: RPM), with music
composed by Gary Scott (who also composed the music cues to signal scene changes and promo breaks, some of which are styled similarly to the theme), and is
performed by British singer Steve Rushton (who is only credited for performing the theme in the second season).
</item 38>

<item 39>
The One with Monica and Chandler's Wedding
``The One with Monica and Chandler's Wedding ''is a double length episode of the television sitcom Friends. It first aired on May 17, 2001 as the finale of
season seven. It is usually broadcast in a one - hour slot and presented on DVD as one complete episode, but when the episodes are split the two parts are
differentiated by the suffixes Part 1 and Part 2. For his guest appearance, Gary Oldman was nominated for the Primetime Emmy Award for Outstanding Guest Actor
in a Comedy Series.
</item 39>

<item 40>
A Touch of Frost
A Touch of Frost is a television detective series produced by Yorkshire Television (later ITV Studios) for ITV from 6 December 1992 until 5 April 2010,
initially based on the Frost novels by R. D. Wingfield. Writing credit for the three episodes in the first 1992 series went to Richard Harris.
</item 40>

<item 41>
American Idol
A special tribute to Simon Cowell was presented in the finale for his final season with the show. Many figures from the show's past, including Paula Abdul, made
an appearance.
</item 41>

<item 42>
The Wire
Television HBO Enterprises Release Original network HBO Picture format 480i (4: 3 SDTV) (original broadcast) 1080p (16: 9 HDTV) (2014 remaster) Audio format
Dolby Digital 5.1 Original release June 2, 2002 (2002 - 06 - 02) -- March 9, 2008 (2008 - 03 - 09) External links Website
</item 42>

<item 43>
The Handmaid's Tale (TV series)
The Handmaid's Tale Genre Drama Dystopian fiction Created by Bruce Miller Based on The Handmaid's Tale by Margaret Atwood Starring Elisabeth Moss Joseph Fiennes
Yvonne Strahovski Alexis Bledel Madeline Brewer Ann Dowd O.T. Fagbenle Max Minghella Samira Wiley Composer (s) Adam Taylor Country of origin United States
Original language (s) English No. of seasons No. of episodes 10 (list of episodes) Production Executive producer (s) Bruce Miller Warren Littlefield Reed Morano
Daniel Wilson Fran Sears Ilene Chaiken Producer (s) Margaret Atwood Elisabeth Moss Location (s) Toronto, Ontario Hamilton, Ontario Cambridge, Ontario Running
time 47 -- 60 minutes Production company (s) MGM Television White Oak Pictures The Littlefield Company Daniel Wilson Productions, Inc. Release Original network
Hulu Original release April 26, 2017 (2017 - 04 - 26) -- present External links Website www.hulu.com/the-handmaids-tale
</item 43>

<item 44>
List of Downton Abbey episodes
Downton Abbey is a British period drama television series created by Julian Fellowes and co-produced by Carnival Films and Masterpiece. It first aired on ITV in
the United Kingdom on 26 September 2010, and on PBS in the United States on 9 January 2011, as part of the Masterpiece Classic anthology. Six series have been
made, the sixth airing in the autumn of 2015 in the UK and Ireland, and in January 2016 in the United States. On 26 March 2015, the sixth series was confirmed
to be the final series, with the final episode airing in the UK on 25 December 2015 on ITV. During the course of the programme, 52 episodes of Downton Abbey
aired over six series.
</item 44>

<item 45>
Dancing with the Stars (American season 24)
2017 1.8 7 10.54 5 (tied) N / A N / A N / A N / A 11 ``Week 10: Season Finale ''May 23, 2017 1.4 5 8.91 7 N / A N / A N / A N / A
</item 45>

<item 46>
Grey's Anatomy (season 13)
The thirteenth season of the American television medical drama Grey's Anatomy premiered on September 22, 2016, in the United States on the American Broadcasting
Company (ABC), and consisted of 24 episodes. The season was ordered on March 3, 2016, along with ABC's other shows. The season is produced by ABC Studios, in
association with ShondaLand Production Company and The Mark Gordon Company; the showrunner being Shonda Rhimes.
</item 46>

<item 47>
How I Met Your Mother
The series concerns the adventures of Ted Mosby (played by Josh Radnor) narrating the story of how he met the mother of his children. The story goes into a
flashback and starts in 2005 with a 27 - year - old Ted Mosby living in New York City and working as an architect; the narrative deals primarily with his best
friends, including the long - lasting couple Marshall Eriksen (Jason Segel) and Lily Aldrin (Alyson Hannigan), womanizing - playboy Barney Stinson (Neil Patrick
Harris), and news reporter Robin Scherbatsky (Cobie Smulders). The lives of all characters are entwined in each others. The series explores many storylines,
including a ``will they or wo n't they ''relationship between Robin and each of the two single male friends, Marshall and Lily's relationship, and the ups and
downs of the characters' careers.
</item 47>

<item 48>
The Sopranos (season 6)
The sixth and final season of the HBO drama series The Sopranos was broadcast in two parts, the first beginning on March 12, 2006 and ending after twelve
episodes on June 4, 2006. The first of the final nine episodes premiered on April 8, 2007 with the series finale airing on June 10, 2007. The season was
initially meant to consist of twenty episodes, but creator David Chase asked for one more to properly round out the story. The first part was released on DVD in
region 1 on November 7, 2006, and on Blu - ray on December 19, 2006. The second part was released on DVD and Blu - ray on October 23, 2007.
</item 48>

<item 49>
Death of a Composer
The Death of a Composer is a series of ten opera libretti by Peter Greenaway dealing with the deaths of ten 20th-century composers from Anton Webern to John
Lennon. All ten composers left behind ten common clues related to their deaths. Greenaway was interested in this commonality and explored this in the operas,
each written or to be written by a different composer. Louis Andriessen finished "Rosa - A Horse Drama" in 1995. Geoffrey Fallthius is a fictional character
from Greenaway's "The Falls", a pupil of Tulse Luper. Indeed, aside from Webern and Lennon, all of the composers are fictitious.
</item 49>

<item 50>
True Blood (season 7)
The seventh and final season of the HBO supernatural drama series True Blood premiered on June 22, 2014 and contained ten episodes. The season was ordered on
July 15, 2013. At the beginning of September it was announced that it would be the final season. The season was preceded by a farewell special entitled
``Farewell to Bon Temps '', in which executive producers Alan Ball and Brian Buckner united with various cast members to reminisce about the series and gave a
special preview of the final season.
</item 50>

<item 51>
List of Star Trek composers and music
Dennis McCarthy Star Trek Generations Deep Space Nine The Next Generation, Deep Space Nine, Voyager, Enterprise Leonard Rosenman Star Trek IV: The Voyage Home
Fred Steiner The Original Series, The Next Generation (episode`` Code of Honor'') Diane Warren Enterprise
</item 51>

<item 52>
List of longest-running United States television series
62 years 60 The Open Mind Syndicated May 1956 present Longest - running public television program.
</item 52>

<item 53>
The Big Story (radio and TV series)
The Big Story is an American radio and television crime drama which dramatized the true stories of real-life newspaper reporters. The only continuing character
was the narrator, Bob Sloane.
</item 53>

<item 54>
Family Guy (season 7)
Family Guy's seventh season first aired on the Fox network in sixteen episodes from September 28, 2008 to May 17, 2009 before being released as two DVD box sets
and syndicated. The animated television series follows the dysfunctional Griffin family (father Peter, mother Lois, daughter Meg, son Chris, baby Stewie and
their anthropomorphic dog Brian), who reside in the town of Quahog. The show features the voices of series creator Seth MacFarlane, Alex Borstein, Seth Green,
and Mila Kunis in the roles of the Griffin family. The executive producers for the seventh season were MacFarlane, Danny Smith, David Goodman and Chris
Sheridan. Goodman and Sheridan served as showrunners for season seven.
</item 54>

<item 55>
Cheryl Heuton
Cheryl Heuton is an American television writer and producer. Along with her husband and writing partner Nicolas Falacci, she co-created the television series
"Numb3rs" (2005). The couple created the show, a mathematics-centered departure from standard-fare Hollywood programming, to combat anti-intellectualism.
Falacci and Heuton were awarded the Carl Sagan Award for Public Understanding of Science in 2005 and, with "Numb3rs", the National Science Board′s Public
Service Award in 2007. Heuton and Falacci also co-wrote the TV movie "The Arrangement" (2013), an adaptation of Elmore Leonard’s story “When the Women Come Out
to Dance.”
</item 55>

<item 56>
List of Black Mirror episodes
As of 29 December 2017, 19 episodes of Black Mirror have been released, including one special, concluding the fourth series. On 5 March 2018, Netflix ordered a
fifth series of Black Mirror.
</item 56>

<item 57>
List of longest-running United States television series
CBS November 14, 1979 April 30, 1980 PBS February 9, 1981 May 6, 1981 CBS December 1, 1981 January 29, 1989 ABC April 30, 1989 April 23, 1995 CBS December 10,
1995 April 24, 2011 ABC November 27, 2011 April 20, 2014 Hallmark Channel November 30, 2014 present 66 years 66 Today (NBC News) NBC January 14, 1952 present
15,785 + Longest - running morning show. 65 years 63 ABC World News Tonight (ABC News) ABC September 1953 present 15,722 + 64 years 62 The Tonight Show NBC
September 27, 1954 present 12,237 World's longest - running talk show 63 years 62 Face the Nation (CBS News) CBS November 7, 1954 present 62 years 61 It Is
Written Syndicated March 1, 1956 present Longest - running religious television program to broadcast in color.
</item 57>

<item 58>
The Handmaid's Tale (TV series)
The Handmaid's Tale Genre Drama Dystopian fiction Created by Bruce Miller Based on The Handmaid's Tale by Margaret Atwood Starring Elisabeth Moss Joseph Fiennes
Yvonne Strahovski Alexis Bledel Madeline Brewer Ann Dowd O.T. Fagbenle Max Minghella Samira Wiley Amanda Brugel Composer (s) Adam Taylor Country of origin
United States Original language (s) English No. of seasons No. of episodes 23 (list of episodes) Production Executive producer (s) Bruce Miller Warren
Littlefield Reed Morano Daniel Wilson Fran Sears Ilene Chaiken Producer (s) Margaret Atwood Elisabeth Moss Production location (s) Toronto, Ontario Hamilton,
Ontario Cambridge, Ontario Vaughan, Ontario Running time 47 -- 63 minutes Production company (s) Daniel Wilson Productions, Inc. The Littlefield Company White
Oak Pictures MGM Television Release Original network Hulu Original release April 26, 2017 (2017 - 04 - 26) -- present (present) External links Website
</item 58>

<item 59>
Once Upon a Time... Planet Earth
Il était une fois... notre Terre (English, Once Upon a Time... Planet Earth) is a French animated TV series directed by Albert Barillé. The series was initially
broadcast since 22 December 2008 on France 3. This series was the belated finale of the "Once Upon a Time..." educational television franchise, and its original
premise was set up from "Once Upon a Time... the Earth (and Tomorrow?)", the finale episode of the first series "Once Upon a Time... Man", thus finally going
back to the beginning where it all started and ended. The series' premiere also coincided with the 30th anniversary milestone of the said educational animation
franchise.
</item 59>

<item 60>
Teech
Teech is an American sitcom that briefly aired on CBS as part of its 1991 Fall lineup. The series was co-produced by Nikndaph Productions in association with
Columbia Pictures Television for CBS.
</item 60>

<item 61>
The Haves and the Have Nots (TV series)
The Haves and the Have Nots Genre Soap opera Crime thriller Created by Tyler Perry Written by Tyler Perry Directed by Tyler Perry Starring Tika Sumpter Crystal
Fox Tyler Lepley Renee Lawless Aaron O'Connell Peter Parros Angela Robinson Gavin Houston Eva Tamargo John Schneider Jaclyn Betham Shari Headley Allison McAtee
Danielle Deadwyler Brett Davis Jon Chaffin Presilah Nunez Nicholas James Nick Sagar Antoinette Robertson Theme music composer Elvin Ross Country of origin
United States Original language (s) English No. of seasons 6 No. of episodes 138 (list of episodes) Production Executive producer (s) Tyler Perry Ozzie Areu
Mark E. Swinton Will Areu Camera setup Multiple camera Running time 42 minutes Production company (s) Tyler Perry Studios Release Original network Oprah Winfrey
Network Picture format 480i HDTV 1080i Original release May 28, 2013 (2013 - 05 - 28) -- present (present) External links Website Production website
</item 61>

<item 62>
The Mother (How I Met Your Mother)
The story of how Ted met The Mother is the framing device behind the series; many facts about her are revealed throughout the series, including the fact that
Ted once unwittingly owned her umbrella before accidentally leaving it behind in her apartment. Ted and The Mother meet at the Farhampton train station
following Barney Stinson and Robin Scherbatsky's wedding; this scene is shown in ``Last Forever '', the series finale. The Mother's death from an unspecified
terminal illness in 2024, also revealed in the series finale, received a mixed reaction from fans.
</item 62>

<item 63>
Star Trek
While the show initially enjoyed high ratings, the average rating of the show at the end of its first season dropped to 52nd out of 94 programs. Unhappy with
the show's ratings, NBC threatened to cancel the show during its second season. The show's fan base, led by Bjo Trimble, conducted an unprecedented letter -
writing campaign, petitioning the network to keep the show on the air. NBC renewed the show, but moved it from primetime to the ``Friday night death slot '',
and substantially reduced its budget. In protest Roddenberry resigned as producer and reduced his direct involvement in Star Trek, which led to Fred Freiberger
becoming producer for the show's third and final season. Despite another letter - writing campaign, NBC cancelled the series after three seasons and 79
episodes.
</item 63>

<item 64>
Can't Pay? We'll Take It Away!
The first series introduces five initial cast members: Paul Bohill, Steve Pinner, Mike Allonby, Terry Jones, and Steve Wood. The day after the broadcast of the
first programme, Allonby died aged 47 at his home in Wales. Both Jones and Wood subsequently only appeared in the first series, with Bohill and Pinner (High
Court Solutions) the only two cast members who went on to appear in series two. The first three episodes became the most watched programme on the channel that
week, with episodes four and five placing at second and third, respectively.
</item 64>

<item 65>
Callie Torres
Callie and Arizona have a five - year relationship, ultimately marrying in the seventh season and divorcing in the eleventh season. Callie starts a new
relationship with Penny Blake and leaves to go to New York with her in the twelfth - season finale. Shonda Rhimes spoke on Ramirez's abrupt departure, saying,
``This one was different because it was n't a big planned thing. I had a different plan going and when Sara came in and said, 'I really need to take this
break,' I was lucky that we'd shot the end of the season with her going to New York. ''
</item 65>

<item 66>
Goodbye, Sarah Jane Smith
Goodbye, Sarah Jane Smith is a two-part story of "The Sarah Jane Adventures" which was broadcast on CBBC on 15 and 16 November 2010. It is the sixth and final
story of the fourth series and is also the last to feature the robot dog K9.
</item 66>

<item 67>
Evil Con Carne
Evil Con Carne is an American animated series/spin-off of "Grim & Evil" and sister show of "The Grim Adventures of Billy & Mandy", created by Maxwell Atoms. The
series first appeared on Cartoon Network during the show "Grim & Evil", along with "The Grim Adventures of Billy & Mandy". The two series later became separate
programs in 2003. While "The Grim Adventures of Billy & Mandy" ran for six seasons, "Evil Con Carne" only ran for fourteen episodes and ended on October 22,
2004. It was also part of Cartoon Network's brand, "Cartoon Cartoons", and is the 15th and final cartoon of the series (albeit when it was part of "Grim &
Evil", due to the "Cartoon Cartoons" brand being temporarily discontinued earlier in October 2003; the show itself is considered by some to be a "Cartoon
Cartoon" regardless). An official series finale, titled "Company Halt", aired on March 16, 2007.
</item 67>

<item 68>
Sabrina the Teenage Witch (disambiguation)
When the series finished its fourth season, several secondary characters left the show, including Martin Mull and Nate Richert. Richert, who played Sabrina's
boyfriend Harvey since the first season, was cut in order to give the show a more ``grown - up look ''as Sabrina was about to attend college. The decision was
later rescinded, and Richert appeared in three episodes of season five and then returned as a series regular in season six and seven.
</item 68>

<item 69>
24: Legacy
Consisting of 12 episodes, the show follows the life of war hero Eric Carter (Corey Hawkins) using real time method of narration. Miranda Otto plays Rebecca
Ingram, the former head of the now revived Counter Terrorist Unit in Washington, D.C. Set three years after the events of 24: Live Another Day, it adheres to
the real time concept of covering the events of a 24 - hour period and begins and ends at 12: 00 p.m. However, like Live Another Day, there is a 12 - hour time
jump within the final episode.
</item 69>

<item 70>
Aaron Spelling
Aaron Spelling (April 22, 1923 – June 23, 2006) was an American film and television producer. Some of his works include the TV programs Charlie's Angels
(1976–81), The Love Boat (1977–86), Hart to Hart (1979–84), Dynasty (1981–89), Beverly Hills, 90210 (1990–2000), 7th Heaven (1996–2007), and Charmed
(1998–2006). He also served as producer of Mod Squad (1968-1973), The Rookies (1972-1976), and Sunset Beach (1997-1999).
</item 70>

<item 71>
Don't Stop Believin'
A reprise of the Pilot version is featured in the 2015 episode`` 2009''.
</item 71>

<item 72>
New York, I Love You XOXO
Gossip Girl follows the lives of a group of young adults coming from a wealthy background. In this final episode, the death of Bart Bass rushes Chuck Bass (Ed
Westwick) to marry Blair Waldorf (Leighton Meester) and the identity of Gossip Girl is revealed. A five - year flash forward takes place and shows the wedding
of Dan Humphrey (Penn Badgley) to Serena van der Woodsen (Blake Lively).
</item 72>

<item 73>
Earl Pomerantz
Earl Pomerantz (born February 4, 1945 in Toronto, Ontario, Canada) is best known for his work as a television script writer. Pomerantz created the network
television series "Major Dad", "Family Man" and "Best of the West", and wrote scripts for such shows as "The Mary Tyler Moore Show", "The Bob Newhart Show",
"Taxi", "Cheers", "Newhart", "The Cosby Show" and "Major Dad". He has won two Primetime Emmy Awards, a Writers Guild of America Award, the Humanitas Prize and a
CableACE Award.
</item 73>

<item 74>
The Quarterback (Glee)
``The Quarterback ''is the third episode of the fifth season of the American musical television series Glee, and the ninety - first episode overall. Written by
all three of the show's creators -- Ryan Murphy, Brad Falchuk and Ian Brennan -- and directed by Falchuk, it first aired on Fox in the United States on October
10, 2013. The episode features the death of character Finn Hudson, and a tribute to Finn and to actor Cory Monteith, who played Finn starting with the show's
pilot, and who died on July 13, 2013. The episode's plot centers on the impact Finn's death has on the characters, specifically Kurt Hummel (Chris Colfer), Will
Schuester (Matthew Morrison), Santana Lopez (Naya Rivera), Noah Puckerman (Mark Salling), and Rachel Berry (Lea Michele).
</item 74>

<item 75>
Julie (TV series)
Julie is an American sitcom starring Julie Andrews which aired on ABC from May 30 to July 4, 1992. Blake Edwards, then Andrews' husband, was the director and
executive producer of the series.
</item 75>

<item 76>
Tim Long
Tim Long (born June 14, 1969) is a comedy writer born in Brandon, Manitoba, Canada. Tim calls Exeter, Ontario, Canada his home town and has written for "The
Simpsons", "Politically Incorrect", "Spy Magazine" and the "Late Show with David Letterman". Currently credited as a consulting producer on "The Simpsons", Long
was - until Season 20 - credited as an executive producer. His work has also recently appeared in the New York Times and The New Yorker. He also wrote the
episode "Mr Roboto" for YTV's "Mr. Young".
</item 76>

<item 77>
One Tree Hill (season 6)
Season six is the final season for original cast members Chad Michael Murray and Hilarie Burton. Their characters, Lucas and Peyton, leave Tree Hill with their
newborn baby in the finale.
</item 77>

<item 78>
Yes/No (Glee)
``Yes / No ''is the tenth episode of the third season of the American musical television series Glee, and the fifty - fourth overall. Written by Brad Falchuk
and directed by Eric Stoltz, the episode aired on Fox in the United States on January 17, 2012. It contains the revelation of an elopement, and two marriage
proposals, including the proposal by Will Schuester (Matthew Morrison) to Emma Pillsbury (Jayma Mays).
</item 78>

<item 79>
List of Gavin & Stacey episodes
The show was produced by Baby Cow Productions for BBC Wales. It ran for a total of 20 episodes, broadcast from 13 May 2007 to 1 January 2010, comprising three
series and two Christmas specials. Initially, the series was shown on (now digital - only since 2016) channel BBC Three, but a growing following meant that it
was subsequently moved to BBC Two, and finally BBC One. The last episodes of the final series formed a significant part of the prime time BBC seasonal
programming, and were broadcast on Christmas Day 2009 and New Year's Day 2010.
</item 79>

<item 80>
Highway to Heaven
Highway to Heaven is an American television drama series that ran on NBC from 1984 to 1989. The series aired for five seasons, running a total of 111 episodes.
The series starred Michael Landon as Jonathan Smith, and Victor French—-Landon's co-star from "Little House on the Prairie"-—as Mark Gordon. Jonathan is an
angel who has been stripped of his wings and is now "on probation", sent to Earth. He meets Mark, a retired policeman now bouncing from job to job. At first
distrustful of Jonathan, Mark comes to realize his true nature and is then given a job: to assist Jonathan in helping troubled people on Earth. Jonathan and
Mark are given assignments by "The Boss" (i.e. God), where they are required to use their humanity to help various troubled souls overcome their problems.
</item 80>

<item 81>
Samurai Jack (season 5)
The fifth season of Samurai Jack is the final season of the animated series. This season of Samurai Jack follows Jack on a journey that concludes his story. It
premiered on the Toonami programming block of Adult Swim on March 11, 2017 and concluded its run on May 20, 2017. The announcement of the season came in
December 2015, eleven years since the series was originally concluded on Cartoon Network. Genndy Tartakovsky, the series' creator, returned as a director,
writer, and storyboarder for this season. The season received universal acclaim from critics, praising it for its more intense and mature tone.
</item 81>

<item 82>
The Finale (Seinfeld)
``The Finale ''is the two - part series finale of the American sitcom Seinfeld. They are the 179th and 180th episodes of the show and the 23rd and 24th episodes
of the ninth season. It aired on NBC May 14, 1998 to an audience of 76 million viewers. Its initial running time was 1 hour and 15 minutes.
</item 82>

<item 83>
Finale (Smallville)
"Finale" is the title of the two-episode series finale of the superhero television series "Smallville". The episodes are the 21st and 22nd of the 10th season,
and the 216th and 217th episodes overall. The finale originally aired on The CW in the United States on May 13, 2011. The first half was written by Al Septien
and Turi Meyer, and directed by Kevin G. Fair, and the second half was written by Kelly Souders and Brian Peterson, and directed by Greg Beeman.
</item 83>

<item 84>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom starting with season 3) is an American comedy - drama television series developed by
Marti Noxon for the American cable network Bravo. Based on the Girlfriends' Guides book series by Vicki Iovine, the series revolves around Abby McCarthy, a self
- help author who finds solace in new friends and adventures as she faces an impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett,
Necar Zadegan and Paul Adelstein co-star. Janeane Garofalo was part of the main cast for the first seven episodes of season 1 before departing the cast. She was
replaced in episode 8 with Alanna Ubach. Retta recurred during the show's second season before being promoted to the main cast at the start of season 3.
</item 84>

<item 85>
Da Flippity Flop
"Da Flippity Flop" is the nineteenth episode and ninth season finale of "American Dad!", as well as the 152nd episode of the series. The episode aired in the
United States on May 12, 2013, on Fox's Animation Domination lineup. It was written by series co-creator Matt Weitzman and directed by Rodney Clouden.
</item 85>

<item 86>
Cancelled (South Park)
The episode was written by series co-creator Trey Parker and is rated TV-MA in the United States, except on syndicated broadcasts, where it is rated TV-14,
instead. It was originally intended to air as the 100th episode, but "I'm a Little Bit Country" aired as the 100th episode instead.
</item 86>

<item 87>
Westworld (TV series)
Nolan and Joy serve as executive producers, along with J.J. Abrams, Jerry Weintraub, and Bryan Burk. The first season was broadcast between October 2 and
December 4, 2016; it comprised ten episodes. In November 2016, HBO renewed the series for a ten - episode second season, which was broadcast from April 22 to
June 24, 2018. Westworld's debut on HBO had the network's highest viewership ratings for a premiere since the first episode of True Detective in 2014. Moreover,
the series ranks as the most - watched first season of any HBO original series. On May 1, 2018, Westworld was renewed for a third season.
</item 87>

<item 88>
Jesse Stone: Lost in Paradise
Tom Selleck as Jesse Stone Mackenzie Foy as Jenny Luke Perry as Richard, the ``Boston Ripper ''Leslie Hope as Lt. Sydney Greenstreet William Devane as Dr. Dix
William Sadler as Gino Fish Amelia Rose Blaire as Charlotte / Amelia Hope Gloria Reuben as Thelma Gleffey Al Sapienza as Bruce Davies Tara Yelland as Mavis
Davies Alex Carter as Detective Dan Leary Christine Tizzard as Amanda Kohl Sudduth as Luther`` Suitcase'' Simpson Kerri Smith as Sister Mary John Ned the Dog as
Steve
</item 88>

<item 89>
Smallville
Smallville is an American television series developed by writer-producers Alfred Gough and Miles Millar, based on the DC Comics character Superman created by
Jerry Siegel and Joe Shuster. The series, initially broadcast by The WB, premiered on October 16, 2001. After "Smallville"s fifth season, The WB and UPN merged
to form The CW, the series' later United States broadcaster. "Smallville", which ended its tenth and final season on May 13, 2011, follows Clark Kent (Tom
Welling) in the fictional town of Smallville, Kansas, before he becomes known as Superman. The first four seasons focus on Clark and his friends in high school.
After season five "Smallville" ventures into adult settings, eventually focusing on his career at the "Daily Planet" and introducing other DC comic-book
superheroes and villains.
</item 89>

<item 90>
This Is America, Charlie Brown
This Is America, Charlie Brown is an eight-part animated television miniseries, that depicts a series of events in American history featuring characters from
the Charles M. Schulz comic strip "Peanuts". It aired from 1988 to 1989 on CBS. The first four episodes aired as a weekly series in October and November 1988;
the final four episodes aired monthly from February to May 1989.
</item 90>

<item 91>
The Sopranos (season 6)
The sixth and final season of the HBO drama series "The Sopranos" was broadcast in two parts, the first beginning on March 12, 2006 and ending after twelve
episodes on June 4, 2006. The first of the final nine episodes premiered on April 8, 2007 with the series finale airing on June 10, 2007. The season was
initially meant to consist of twenty episodes, but creator David Chase asked for one more to properly round out the story. The first part was released on DVD in
region 1 on November 7, 2006, and on Blu-ray on December 19, 2006. The second part was released on DVD and Blu-ray on October 23, 2007.
</item 91>

<item 92>
List of longest-running United States television series
Length Number of seasons Series Network First broadcast Last broadcast Number of episodes Notes 70 years 69 Meet the Press (NBC News) NBC November 6, 1947
present 3,600 + (weekly) Longest - running show. 70 years 68 CBS Evening News (CBS News) CBS May 3, 1948 present 16,400 + Longest - running network newscast. 69
years 67 Music & the Spoken Word Syndicated October 1949 present 4,500 + Longest - running non-news television program. 66 years 65 Hallmark Hall of Fame NBC
December 24, 1951 * December 17, 1978 243 + Not broadcast on a regular schedule, with only a limited number of productions per year.
</item 92>

<item 93>
Broken (Once Upon a Time)
``Broken ''was co-written by co-creators Edward Kitsis and Adam Horowitz, while being directed by V veteran Ralph Hemecker. With the curse broken in the first
season finale, the writers felt that they could now go farther with each of the characters. In an attempt to instill a`` whole different vibe'' into the series,
they envisioned a larger ambition than the previous season. Horowitz explained, ``We have been allowed to do more at the start of the (season). Without
addressing the budget, everybody at the studio is on board with this as a big - canvas show... A lot of it actually is the learning - curve aspect of season 1,
where we figured out what we can do and how to do it well. We learned how to maximize our bang for our buck. The biggest key is time. If we can figure out our
stories far enough in advance, the more time our effects team and department heads will have. ''
</item 93>

<item 94>
Dreamscaperers
``Dreamscaperers ''is the nineteenth episode of the first season in the animated series Gravity Falls. The episode is the first of the two - part season finale,
the second being`` Gideon Rises''. It was first broadcast on July 12, 2013, on the Disney Channel. It was written by series creator Alex Hirsch, alongside Matt
Chapman and Tim McKeon, and directed by Joe Pitt and John Aoshima. It marks the first appearance of Bill Cipher.
</item 94>

<item 95>
Who's the Boss?
By the fall of 1990, with Samantha beginning college and Jonathan in high school, Who's the Boss?, like other series getting on in years, added a new younger
cast member. Producers brought in five - year - old Billy (Jonathan Halyalkar), a kid from the Micellis' old Brooklyn neighborhood, whose grandmother left Billy
in Tony's care. He moved in with the Bower family in season 7. Billy was a comic foil to Tony, but also attempted to get into the mix in other characters'
storylines. He only lasted that season, however. In the E! True Hollywood Story about the series, Katherine Helmond remarked that Halyalkar was a gifted
performer, but had difficulty catching up to the pace of the acting and timing the senior cast members had long established with each other. He was written out
of the show at the end of the season. In the beginning of season 8, it was briefly explained that Billy had gone to live with another foster family.
</item 95>

<item 96>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 96>

<item 97>
Concluding
Concluding is a novel by British writer Henry Green first published in 1948. It is set entirely on the expansive and idyllic premises of a state-run institution
for girls somewhere in rural England and chronicles the events of one summer's day—a Wednesday, and "Founder's Day"—in the lives of the staff, the students, and
several other people living on the grounds. During that day, two girls go missing.
</item 97>

<item 98>
Shooter (TV series)
Shooter Promo art Genre Drama Action Thriller Based on Point of Impact by Stephen Hunter Developed by John Hlavin Starring Ryan Phillippe Shantel VanSanten
Cynthia Addai - Robinson Eddie McClintock Omar Epps Josh Stewart Gerald McRaney Composer (s) Bobby Krlic Country of origin United States Original language (s)
English No. of seasons No. of episodes 31 (list of episodes) Production Executive producer (s) Lorenzo di Bonaventura John Hlavin Stephen Levinson Mark Wahlberg
Producer (s) Ryan Phillippe Production location (s) Vancouver, British Columbia Santa Clarita, California Cinematography Michael Eley Jamie Reynoso Editor (s)
Gary D. Roach William Yeh Amy McGrath Zack Arnold Production company (s) Leverage Entertainment Closest to the Hole Productions Universal Cable Productions
Paramount Television Distributor NBCUniversal Television Distribution CBS Television Distribution Release Original network USA Network Original release November
15, 2016 (2016 - 11 - 15) -- September 13, 2018 (2018 - 09 - 13) External links Website
</item 98>

<item 99>
McLeod's Daughters (season 5)
In the fifth season finale, Tess has a recurring dream about Nick. Meanwhile, Stevie tries to put off her feelings about Alex, but ca n't do it anymore, so she
goes to lay it on the line. Alex and Sandra, however, suffer from Harry's dismissal of them and the moving on Nick, and the two end up in the shack Harry wants
renovated to lure Sally back. The shack catches on fire and Stevie is there to save them, but the timing for Alex is n't right for Stevie to tell him her
feelings. And, Jodi gets the DNA results back - she is Jack McLeod's daughter, but when she goes to tell Tess, Tess is sleeping. The two do not notice that
Nick's watch has started to tick again.
</item 99>

<item 100>
Dancing with the Stars (American season 24)
Episode Air date Rating / Share (18 -- 49) Viewers (millions) 18 -- 49 rank (Weekly) DVR 18 -- 49 DVR Viewers (millions) Total 18 -- 49 Total Viewers ``Week 1:
Premiere ''March 20, 2017 2.1 7 12.09 6 (tied) N / A 2.18 N / A 14.27`` Week 2'' March 27, 2017 1.7 6 11.12 11 (tied) N / A N / A N / A N / A ``Week 3: Vegas
Night ''April 3, 2017 1.5 5 10.47 13 (tied) N / A N / A N / A N / A`` Week 4: Most Memorable Year Night'' April 10, 2017 1.6 6 10.31 6 (tied) N / A 1.85 N / A
12.16 5 ``Week 5: Disney Night ''April 17, 2017 1.
</item 100>
=== END ITEM id=f6e6aa5f3bdd4679 ===
