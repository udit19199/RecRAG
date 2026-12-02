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

=== ITEM id=ac2163ef3c8f986c ===
Gold sentences and facts:
Sentence 0: Cast Character Rank / Position Seasons Notes Regular Recurring Guest Christopher Meloni Elliot Stabler Detective 1 -- 12 Mariska Hargitay Olivia Benson Lieutenant 1 -- Richard Belzer John Munch DA Investigator 1 -- 15 15 , 17 Dann Florek Donald Cragen Captain 1 -- 15 16 Michelle Hurd Monique Jeffries Detective 1 -- 2 Stephanie March Alexandra Cabot Assistant District Attorney 2 -- 5 , 11 2 , 10 , 13 6 Ice - T Odafin `` Fin '' Tutuola Detective 2 -- Tamara Tunie Melinda Warner Medical Examiner 7 -- 12 2 -- 6 , 13 -- 17 19 B.D. Wong George Huang FBI Special Agent 4 -- 12 2 -- 3 13 -- 15 , 17 Diane Neal Casey Novak Senior Assistant District Attorney 5 -- 9 13 12 Adam Beach Chester Lake Detective 9 8 Michaela McManus Kim Greylek Assistant District Attorney 10 Danny Pino Nick Amaro Detective 13 -- 16 Kelli Giddish Amanda Rollins Detective 13 -- Raúl Esparza Rafael Barba Assistant District Attorney 15 -- 14 Peter Scanavino Dominick Carisi Jr . Detective 16 -- 16
  Fact 0.0: Christopher Meloni plays Elliot Stabler.
  Fact 0.1: Elliot Stabler is a Detective.
  Fact 0.2: Christopher Meloni's season entry is 1 to 12.
  Fact 0.3: Mariska Hargitay plays Olivia Benson.
  Fact 0.4: Olivia Benson is a Lieutenant.
  Fact 0.5: Mariska Hargitay's season entry starts at season 1.
  Fact 0.6: Richard Belzer plays John Munch.
  Fact 0.7: John Munch is a DA Investigator.
  Fact 0.8: Richard Belzer's season entries are 1 to 15 and 15 and 17.
  Fact 0.9: Dann Florek plays Donald Cragen.
  Fact 0.10: Donald Cragen is a Captain.
  Fact 0.11: Dann Florek's season entries are 1 to 15 and 16.
  Fact 0.12: Michelle Hurd plays Monique Jeffries.
  Fact 0.13: Monique Jeffries is a Detective.
  Fact 0.14: Michelle Hurd's season entry is 1 to 2.
  Fact 0.15: Stephanie March plays Alexandra Cabot.
  Fact 0.16: Alexandra Cabot is an Assistant District Attorney.
  Fact 0.17: Stephanie March's season entries are 2 to 5, 11, 2, 10, 13, and 6.
  Fact 0.18: Ice - T plays Odafin "Fin" Tutuola.
  Fact 0.19: Odafin "Fin" Tutuola is a Detective.
  Fact 0.20: Ice - T's season entry starts at season 2.
  Fact 0.21: Tamara Tunie plays Melinda Warner.
  Fact 0.22: Melinda Warner is a Medical Examiner.
  Fact 0.23: Tamara Tunie's season entries are 7 to 12, 2 to 6, 13 to 17, and 19.
  Fact 0.24: B.D. Wong plays George Huang.
  Fact 0.25: George Huang is an FBI Special Agent.
  Fact 0.26: B.D. Wong's season entries are 4 to 12, 2 to 3, 13 to 15, and 17.
  Fact 0.27: Diane Neal plays Casey Novak.
  Fact 0.28: Casey Novak is a Senior Assistant District Attorney.
  Fact 0.29: Diane Neal's season entries are 5 to 9, 13, and 12.
  Fact 0.30: Adam Beach plays Chester Lake.
  Fact 0.31: Chester Lake is a Detective.
  Fact 0.32: Adam Beach's season entries are 9 and 8.
  Fact 0.33: Michaela McManus plays Kim Greylek.
  Fact 0.34: Kim Greylek is an Assistant District Attorney.
  Fact 0.35: Michaela McManus's season entry is 10.
  Fact 0.36: Danny Pino plays Nick Amaro.
  Fact 0.37: Nick Amaro is a Detective.
  Fact 0.38: Danny Pino's season entry is 13 to 16.
  Fact 0.39: Kelli Giddish plays Amanda Rollins.
  Fact 0.40: Amanda Rollins is a Detective.
  Fact 0.41: Kelli Giddish's season entry starts at season 13.
  Fact 0.42: Raúl Esparza plays Rafael Barba.
  Fact 0.43: Rafael Barba is an Assistant District Attorney.
  Fact 0.44: Raúl Esparza's season entry is 15 to 14.
  Fact 0.45: Peter Scanavino plays Dominick Carisi Jr.
  Fact 0.46: Dominick Carisi Jr. is a Detective.
  Fact 0.47: Peter Scanavino's season entry is 16 to 16.

Retrieved items:
<item 1>
Law & Order: Special Victims Unit
The last round had been narrowed down to seven finalists . For the female lead , Detective Olivia Benson , actresses Samantha Mathis , Reiko Aylesworth , and
Mariska Hargitay were being considered . For the male role , Detective Elliot Stabler , the finalists were Tim Matheson , John Slattery , Nick Chinlund , and
Christopher Meloni . Hargitay and Meloni had auditioned in the final round together and , after the actors left , there was a moment of dead silence , after
which Wolf blurted out , `` Oh well . There 's no doubt who we should choose -- Hargitay and Meloni . '' Wolf believed the duo had the perfect chemistry
together from the first time he saw them together , and they ended up being his first choice . Garth Ancier , then head of NBC Entertainment , agreed , and the
rest of the panel assembled began voicing their assent . The first actor to be cast for the show was Dann Florek .
</item 1>

<item 2>
Law & Order: Special Victims Unit
The unit also works with the Manhattan District Attorney 's office as they prosecute cases and seek justice for SVU 's victims and survivors with precision and
a passion to win and bring closure to the intense investigations . The series often uses stories that are `` ripped from the headlines '' or based on real
crimes . Such episodes take a real crime and fictionalize it by changing some details . Originally the show focused around the detective pairings of Elliot
Stabler & Olivia Benson and John Munch & Brian Cassidy . Stabler is a seasoned veteran of the unit who has seen it all and tries his best to protect his family
from the horrors he sees every day . His partner Benson 's difficult past as the child of a rape victim is the reason she joined the unit . Backing them up is
John Munch , and his first partner Brian Cassidy . Munch is a transfer from Baltimore 's homicide unit , who brings his acerbic wit , conspiracy theories , and
street - honed investigative skills . Whilst Cassidy is young and eager to learn from his fellow detectives . These two detective teams received support from
Detectives Monique Jeffries and Ken Briscoe .
</item 2>

<item 3>
Graph query row:
series: Law & Order: Special Victims Unit: The First Year
cast: [{'actor': 'Richard Belzer', 'character': 'Law & Order: Special Victims Unit', 'role': None, 'fact': None, 'relationship': 'RELATED_TO'}, {'actor':
'Christopher Meloni', 'character': 'Detective Elliot Stabler', 'role': None, 'fact': None, 'relationship': 'RELATED_TO'}, {'actor': 'Christopher Meloni',
'character': 'Elliot Stabler', 'role': None, 'fact': None, 'relationship': 'RELATED_TO'}, {'actor': 'Christopher Meloni', 'character': 'Outstanding Lead Actor
in a Drama Series', 'role': None, 'fact': 'nominated in 2006', 'relationship': 'RELATED_TO'}, {'actor': 'Christopher Meloni', 'character': 'Law & Order: Special
Victims Unit', 'role': None, 'fact': None, 'relationship': 'RELATED_TO'}, {'actor': 'Christopher Meloni', 'character': 'Warren Leight', 'role': None, 'fact':
None, 'relationship': 'RELATED_TO'}, {'actor': 'Christopher Meloni', 'character': 'Wolf', 'role': None, 'fact': None, 'relationship': 'RELATED_TO'}, {'actor':
'Dann Florek', 'character': 'Exiled: A Law & Order Movie', 'role': None, 'fact': None, 'relationship': 'RELATED_TO'}, {'actor': 'Dann Florek', 'character':
'Wolf', 'role': None, 'fact': None, 'relationship': 'RELATED_TO'}, {'actor': 'Dann Florek', 'character': 'Law & Order: Special Victims Unit', 'role': None,
'fact': None, 'relationship': 'RELATED_TO'}, {'actor': 'Dann Florek', 'character': 'Captain Don Cragen', 'role': None, 'fact': None, 'relationship':
'RELATED_TO'}, {'actor': 'Dann Florek', 'character': 'Law & Order', 'role': None, 'fact': None, 'relationship': 'RELATED_TO'}, {'actor': 'Michelle Hurd',
'character': 'Monique Jeffries', 'role': None, 'fact': None, 'relationship': 'RELATED_TO'}, {'actor': 'Michelle Hurd', 'character': 'Leap Years', 'role': None,
'fact': None, 'relationship': 'RELATED_TO'}, {'actor': 'Michelle Hurd', 'character': 'Law & Order: Special Victims Unit', 'role': None, 'fact': None,
'relationship': 'RELATED_TO'}, {'actor': 'Ice-T', 'character': 'Exiled', 'role': None, 'fact': None, 'relationship': 'RELATED_TO'}, {'actor': 'Ice-T',
'character': 'Wolf', 'role': None, 'fact': None, 'relationship': 'RELATED_TO'}, {'actor': 'Ice-T', 'character': 'New York Undercover', 'role': None, 'fact':
None, 'relationship': 'RELATED_TO'}, {'actor': 'Ice-T', 'character': 'Odafin Tutuola', 'role': None, 'fact': None, 'relationship': 'RELATED_TO'}, {'actor':
'Ice-T', 'character': 'Law & Order: Special Victims Unit (season 19)', 'role': None, 'fact': None, 'relationship': 'RELATED_TO'}, '(+62 more)']
</item 3>

<item 4>
Law & Order: Special Victims Unit
Series overview ( edit ) In the criminal justice system , sexually based offenses are considered especially heinous . In New York City , the dedicated
detectives who investigate these vicious felonies are members of an elite squad known as the Special Victims Unit . These are their stories . -- Opening
narration spoken by Steven Zirnkilton Based out of the New York City Police Department 's 16th precinct in Manhattan , Law & Order : Special Victims Unit delves
into the dark side of the New York underworld as the detectives of a new elite force , the Special Victims Unit ( SVU for short ) , investigate and prosecute
various sexually - oriented crimes including rape , pedophilia , and domestic violence . They also investigate the abuses of children , the disabled and elderly
victims of non-sexual crimes who require specialist handling . All the while trying to balance the effects of the investigation on their own lives . Its stories
also touch on the political and societal issues associated with gender identity , sexual preferences , and equality rights . While the victim is often murdered
, this is not always the case , and victims frequently play prominent roles in episodes .
</item 4>

<item 5>
Law & Order: Special Victims Unit
Commanding officers Donald Cragen Olivia Benson Assistant District Attorneys Alexandra Cabot Casey Novak Kim Greylek Rafael Barba Doctors George Huang Melinda
Warner Other characters Barry Moredock Brian Cassidy Elizabeth Donnelly Michael Cutter Sonya Paxton Jack McCoy Seasons Episodes Season 1 5 6 7 8 9 10 11 12 13
14 15 16 17 18 19 Notable episodes `` Payback '' `` 911 '' `` Authority '' `` Cold '' `` Zebras '' `` Behave '' `` Smoked '' `` Scorched Earth '' `` Justice
Denied '' `` Father Dearest '' `` Rhodium Nights '' `` Lost Reputation '' `` Above Suspicion '' `` Acceptable Loss '' `` Manhattan Vigil '' `` Comic Perversion
'' `` Glasgowman 's Wrath '' `` Chicago Crossover '' See also Cast members Awards and nominations Law & Order franchise Chicago franchise Chicago Fire
Characters Matthew Casey Kelly Severide Episodes Season 1 5 6 Chicago P.D.
</item 5>

<item 6>
Law & Order: Special Victims Unit
52 8.31 18 21 September 21 , 2016 ( 2016 - 09 - 21 ) 7.83 May 24 , 2017 ( 2017 - 05 - 24 ) 6.22 2016 -- 17 No. 48 7.39 19 24 September 27 , 2017 ( 2017 - 09 -
27 ) 5.67 TBA TBA 2017 - 18 TBA TBA Awards and honors ( edit ) Main article : List of awards and nominations received by Law & Order : Special Victims Unit Law
& Order : Special Victims Unit has received many awards and award nominations . Mariska Hargitay has twice been nominated for a Golden Globe Award and won once
in 2005 . The show has been nominated numerous times for the Emmy Award . Mariska Hargitay has been nominated for the Outstanding Lead Actress in a Drama Series
category 8 years in a row beginning in 2004 and won the Emmy in 2006 . Christopher Meloni was nominated for the Outstanding Lead Actor in a Drama Series
category in 2006 .
</item 6>

<item 7>
Law & Order: Special Victims Unit
ABC Medianet . June 1 , 2005 . Archived from the original on February 29 , 2012 . Retrieved March 11 , 2012 . Jump up ^ `` ABC Television Network 2004 -- 2005
Primetime Ranking Report '' . ( June 1 , 2005 ) . ABC Medianet . Retrieved November 6 , 2007 . Archived April 21 , 2012 , at the Wayback Machine . Jump up ^ ``
Weekly Program Rankings : From 09 / 26 / 05 Through 10 / 02 / 05 '' . ABC Medianet . October 4 , 2005 . Archived from the original on February 17 , 2012 .
Retrieved March 13 , 2012 . Jump up ^ `` Weekly Program Rankings : From 05 / 15 / 06 Through 05 / 21 / 06 '' . ABC Medianet . May 23 , 2006 . Archived from the
original on February 29 , 2012 . Retrieved March 13 , 2012 .
</item 7>

<item 8>
Law & Order: Special Victims Unit
On May 12 , 2017 , the series was renewed for a nineteenth season , which premiered on September 27 , 2017 . As of January 17 , 2018 , Law & Order : Special
Victims Unit has aired 421 original episodes . Contents ( hide ) 1 Production 1.1 History and development 1.1. 1 Executive producers 1.2 Filming 1.3 Broadcast
history 1.4 Russian adaptation 2 Casting 2.1 Salaries 3 Cast and characters 4 Series overview 5 Episodes 6 Reception 6.1 U.S. television ratings 6.2 Awards and
honors 7 Broadcast and streaming 7.1 Syndication 8 International broadcast 9 References 9.1 Notes 9.2 Bibliography 10 External links Production ( edit ) History
and development ( edit ) The idea for Law & Order : Special . Victims Unit originated with the 1986 `` preppie murder '' case of Robert Chambers , who strangled
Jennifer Levin , a woman he dated whom he later killed during what he claimed was consensual `` rough sex '' in Manhattan 's Central Park .
</item 8>

<item 9>
Law & Order: Special Victims Unit
External links ( edit ) Wikimedia Commons has media related to Law & Order : Special Victims Unit . Wikiquote has quotations related to : Law & Order : Special
Victims Unit Official website on NBC Law & Order : Special Victims Unit on IMDb Law & Order : Special Victims Unit at TV.com `` List of Law & Order : SVU
Episodes '' . TV Guide . Law & Order : Special Victims Unit on MyNetworkTV Law & Order franchise Series Law & Order ( 1990 -- 2010 ) Law & Order : Special
Victims Unit ( 1999 -- present ) Law & Order : Criminal Intent ( 2001 -- 2011 ) Law & Order : Trial by Jury ( 2005 -- 2006 ) Law & Order : LA ( 2010 -- 2011 )
Law & Order True Crime ( 2017 -- present ) Adaptations Paris enquêtes criminelles ( 2007 -- 2008 ) Law & Order : UK ( 2009 -- 2014 ) Video games Law & Order :
Dead on the Money Law & Order : Double or Nothing Law & Order : Justice Is Served Law & Order : Criminal Intent Law & Order : Legacies Related series Homicide :
</item 9>

<item 10>
Law & Order: Special Victims Unit
It is the current longest running scripted non-animated U.S. primetime TV series since the cancellation of the original Law & Order on May 24 , 2010 and is the
fourth - longest running scripted U.S. primetime TV series on a major broadcast network . Law & Order : Special Victims Unit originally centered almost
exclusively on the detectives of the Special Victims Unit in a fictional version of the 16th Precinct of the New York City Police Department . As the series
progressed , additional supporting characters were added as allies of the detectives in the New York County Manhattan District Attorney 's office ( known as
advisers from the Sex Crimes Bureau ) and the Medical Examiner 's office . Certain episodes will go into detail about detectives ' personal lives and how they
may or may not tie into the crimes dealt with during the show . Typical episodes follow the detectives and their colleagues as they investigate and prosecute
sexually based offenses , child abuse , and crimes against the elderly . The show starred Christopher Meloni as Detective Elliot Stabler and Mariska Hargitay as
Detective Olivia Benson for its first twelve seasons until the former left the cast , unable to come to an agreement on his contract .
</item 10>

<item 11>
Law & Order: Special Victims Unit
Cast and characters ( edit ) Main article : List of Law & Order : Special Victims Unit characters Cast Character Rank / Position Seasons Notes Regular Recurring
Guest Christopher Meloni Elliot Stabler Detective 1 -- 12 Mariska Hargitay Olivia Benson Lieutenant 1 -- Richard Belzer John Munch DA Investigator 1 -- 15 15 ,
17 Dann Florek Donald Cragen Captain 1 -- 15 16 Michelle Hurd Monique Jeffries Detective 1 -- 2 Stephanie March Alexandra Cabot Assistant District Attorney 2 --
5 , 11 2 , 10 , 13 6 Ice - T Odafin `` Fin '' Tutuola Detective 2 -- Tamara Tunie Melinda Warner Medical Examiner 7 -- 12 2 -- 6 , 13 -- 17 19 B.D.
</item 11>

<item 12>
Law & Order: Special Victims Unit
The series follows a unit of investigators in Moscow whose job is to investigate crimes of a sexual nature . The series airs on NTV and is produced by Pavel
Korchagin , Felix Kleiman , and Edward Verzbovski and directed by Dmitry Brusnikin . The screenplays are written by Sergei Kuznvetsov , Elena Karavaeshnikova ,
and Maya Shapovalova . Casting ( edit ) Cast of Law & Order : Special Victims Unit Cast of seasons 4 -- 5 ( 2002 -- 04 ) , from left : Ice - T , Richard Belzer
, Mariska Hargitay , Dann Florek , Christopher Meloni , B.D.
</item 12>

<item 13>
Law & Order: Special Victims Unit
Law & Order : Special Victims Unit - Wikipedia Law & Order : Special Victims Unit Jump to : navigation , search For the current season , see Law & Order :
Special Victims Unit ( season 19 ) . Law & Order : Special Victims Unit Also known as Law & Order : SVU SVU Genre Police procedural Legal drama Thriller Created
by Dick Wolf Starring Christopher Meloni Mariska Hargitay Richard Belzer Dann Florek Michelle Hurd Stephanie March Ice - T B.D. Wong Diane Neal Tamara Tunie
Adam Beach Michaela McManus Danny Pino Kelli Giddish Raúl Esparza Peter Scanavino Opening theme Theme of Law & Order : Special Victims Unit Composer ( s ) Mike
Post Country of origin United States Original language ( s ) English No. of seasons 19 No. of episodes 421 ( list of episodes ) Production Executive producer (
s ) Dick Wolf Robert Palm ( season 1 ) David J.
</item 13>

<item 14>
Law & Order: Special Victims Unit
Talk of the Nation . NPR . Retrieved December 14 , 2009 . Jump up ^ Writer : Michael R. Perry . Director : Constantine Makris ( February 11 , 2000 ) . ``
Limitations '' . Law & Order : Special Victims Unit . Season 1 . Episode 14 . NBC . Jump up ^ Writers : Jeff Eckerle & David J. Burke . Director : Ted Kotcheff
( October 20 , 2000 ) . `` Wrong is Right '' . Law & Order : Special Victims Unit . Season 2 . Episode 1 . NBC . Jump up ^ Brooks , Tim ; Marsh , Earle ( 2007 )
. The Complete Directory to Prime Time Network and Cable TV Shows 1946 - Present ( Ninth Edition ) . Ballantine Books . p. 1695 - 1698 . ISBN 978 - 0 - 345 -
49773 - 4 .
</item 14>

<item 15>
Law & Order: Special Victims Unit
March returned to the show in the tenth season ( after McManus ' departure from the cast ) when Neal Baer proposed Cabot receive a character arc to revitalize
the second part of the season , which would continue through season eleven . Tamara Tunie was cast as medical examiner Melinda Warner in season two after
working with Wolf previously on New York Undercover , Feds , and Law & Order . Warner was initially a recurring character but became a regular character in
season seven , and Tunie was added to the opening credits at that time . When initially cast as Warner , Tunie was appearing as attorney Jessica Griffin on the
CBS daytime soap opera As the World Turns . From 2000 to 2007 ( and again briefly in 2009 ) , she appeared on both series simultaneously . In 2002 , she also
appeared on the Fox espionage - themed drama series 24 , in the recurring role of CTU Acting Director Alberta Green . B.D. Wong was asked to film four episodes
as Dr. George Huang , a Federal Bureau of Investigation ( FBI ) forensic psychiatrist and criminal profiler on loan to the Special Victims Unit .
</item 15>

<item 16>
Law & Order: Special Victims Unit
2017 ( 2017 - 09 - 27 ) TBA TBA TBA Reception ( edit ) U.S. television Ratings ( edit ) Law & Order : Special Victims Unit premiered on Monday , September 20 ,
1999 . After nine episodes , the show was moved to Friday nights , where it found its audience and following its first and second seasons became a Top 20 -
overall show , overcoming the `` Friday night death slot '' phenomenon . Beginning with the season five , the show aired on Tuesdays to compete with CBS '
Judging Amy and ABC 's NYPD Blue . In its later years , Law & Order : Special Victims Unit consistently outperformed Law & Order in the Nielsen ratings for
first run episodes until the latter 's cancellation in 2010 . In 2016 , a New York Times study of the 50 TV shows with the most Facebook Likes found that SVU 's
popularity was `` atypical : generally slightly more popular in rural areas and the Black Belt , but largely restricted to the eastern half of the country . It
's most popular in Albany , N.Y. ; least in Colorado and Utah '' .
</item 16>

<item 17>
Law & Order: Special Victims Unit
1999 ( 1999 - 09 - 20 ) -- present Chronology Related shows Law & Order franchise External links Website Law & Order : Special Victims Unit ( often abbreviated
to Law & Order : SVU or just SVU ) is an American police procedural , legal , crime drama television series set in New York City , where it is also primarily
produced . In the style of the original Law & Order , episodes are often `` ripped from the headlines '' or loosely based on real crimes that have received
media attention . Created by Dick Wolf , the series premiered on NBC on September 20 , 1999 , as the second series in Wolf 's successful Law & Order franchise .
Law & Order : Special Victims Unit has been nominated for and won numerous awards , including the 2006 Emmy for Outstanding Lead Actress in a Drama Series for
Mariska Hargitay , the first , and to date only , Emmy to be received by a regular on any Law & Order series . It is the current longest running scripted
non-animated U.S.
</item 17>

<item 18>
Law & Order: Special Victims Unit
Detective 16 -- 16 Positions Jump up ^ Olivia Benson was previously a Detective ( seasons 1 -- 15 ) and a Sergeant ( seasons 15 -- 17 ) Jump up ^ John Munch was
previously a Detective ( seasons 1 -- 8 ) and a Sergeant ( seasons 9 -- 15 ) ; the character , played by Belzer , first appeared on Homicide : Life on the
Street ( 1993 - 99 ) Jump up ^ Captain Donald Cragen was the commanding officer of the unit until his retirement ( seasons 1 -- 15 ) ; the character , played by
Florek , first appeared in the first three seasons of Law & Order ( 1990 - 93 ) Jump up ^ George Huang was the unit 's forensic psychiatrist and criminal
profiler until his retirement ( seasons 1 -- 15 ) Appearances Jump up ^ Christopher Meloni was first billed as `` starring '' during seasons 1 -- 12 Jump up ^
Mariska Hargitay has been first billed as `` starring '' since season 13 ; she was previously second billed after Meloni .
</item 18>

<item 19>
Law & Order: Special Victims Unit
Wong George Huang FBI Special Agent 4 -- 12 2 -- 3 13 -- 15 , 17 Diane Neal Casey Novak Senior Assistant District Attorney 5 -- 9 13 12 Adam Beach Chester Lake
Detective 9 8 Michaela McManus Kim Greylek Assistant District Attorney 10 Danny Pino Nick Amaro Detective 13 -- 16 Kelli Giddish Amanda Rollins Detective 13 --
Raúl Esparza Rafael Barba Assistant District Attorney 15 -- 14 Peter Scanavino Dominick Carisi Jr .
</item 19>

<item 20>
Law & Order: Special Victims Unit
Wong , Stephanie March Cast of season 9 ( 2007 -- 08 ) , from left : Diane Neal , Wong , Tamara Tunie , Meloni , Florek , Hargitay , Ice - T , Belzer , Adam
Beach Cast of season 10 ( 2008 -- 09 ) from left : Michaela McManus , Wong , Tunie , Meloni , Hargitay , Florek , Belzer , Ice - T The cast of season 15 ( 2013
-- 2014 ) from left : Raúl Esparza , Florek , Danny Pino , Hargitay , Kelli Giddish , Belzer , Ice - T The cast of seasons 17 -- 18 ( 2015 -- 2017 ) . from left
: Esparza , Giddish , Hargitay , Ice - T , Peter Scanavino Casting for the lead characters of Law & Order : Special Victims Unit occurred in the spring of 1999
. Dick Wolf , along with officials from NBC and Studios USA were at the final auditions for the two leads at Rockefeller Center .
</item 20>
=== END ITEM id=ac2163ef3c8f986c ===

=== ITEM id=c0f032c0a0a8bfdf ===
Gold sentences and facts:
Sentence 0: Other applications are short - circuit - proof extra-low voltage transformers for toys or doorbell installations .
  Fact 0.0: Other applications are short-circuit-proof extra-low voltage transformers for toys.
  Fact 0.1: Other applications are short-circuit-proof extra-low voltage transformers for doorbell installations.

Retrieved items:
<item 1>
Transformer types
For voltage ratios that do n't exceed about 3 : 1 , an autotransformer is cheaper , lighter , smaller , and more efficient than an isolating ( two - winding )
transformer of the same rating . Large three - phase autotransformers are used in electric power distribution systems , for example , to interconnect 33 kV and
66 kV sub-transmission networks . Variable autotransformer ( edit ) Variable autotransformer Main article : Autotransformer § Variable autotransformers By
exposing part of the winding coils of an autotransformer , and making the secondary connection through a sliding carbon brush , an autotransformer with a near -
continuously variable turns ratio can be obtained , allowing for wide voltage adjustment in very small increments . Induction regulator ( edit ) Main article :
Induction regulator The induction regulator is similar in design to a wound - rotor induction motor but it is essentially a transformer whose output voltage is
varied by rotating its secondary relative to the primary -- i.e. , rotating the angular position of the rotor . It can be seen as a power transformer exploiting
rotating magnetic fields .
</item 1>

<item 2>
Transformer types
p. 76 . ISBN 9781886606005 . ( hide ) Transformer Types Amorphous metal transformer Austin transformer Autotransformer Buck -- boost transformer Capacitor
voltage transformer Current transformer Distribution transformer Delta - wye transformer Energy efficient transformer Flyback transformer Grounding transformer
Instrument transformer Isolation transformer Dry Isolation transformer Linear variable differential transformer Modulation transformer Neon - sign transformer
Padmount transformer Paraformer Planar transformers Rotary transformer Rotary variable differential transformer Scott - T transformer Trigger transformer
Variable - frequency transformer Zigzag transformer Coils Hybrid coil Induction coil Oudin coil Polyphase coil Repeating coil Tesla coil Trembler coil Topics
Agbioeletric Balun Buchholz relay Bushing Center tap Circle diagram Condition monitoring of transformers Copper loss Dissolved gas analysis Electrical
insulation paper Growler High - leg delta Induction regulator Leakage inductance Magnet wire Metadyne Open - circuit test Polarity Polychlorinated biphenyl
Prolec GE Quadrature booster Resolver Resonant inductive coupling Severity factor Short - circuit test Stacking factor Synchro Tap changer Toroidal inductors
and transformers Transformer oil Transformer oil testing Transformer utilization factor Vector group Retrieved from `` https://en.wikipedia.org/w/index.
</item 2>

<item 3>
Transformer types
1 Uses 1.11 Resonant transformer 1.11. 1 Constant voltage transformer 1.12 Ferrite core 1.12.
</item 3>

<item 4>
Transformer types
Loudspeaker transformer ( edit ) Loudspeaker transformer in old radio In the same way that transformers create high voltage power transmission circuits that
minimize transmission losses , loudspeaker transformers can power many individual loudspeakers from a single audio circuit operated at higher than normal
loudspeaker voltages . This application is common in public address applications . Such circuits are commonly referred to as constant - voltage speaker systems
. Such systems are also known by the nominal voltage of the loudspeaker line , such as 25 - , 70 - and 100 - volt speaker systems ( the voltage corresponding to
the power rating of a speaker or amplifier ) . A transformer steps up the output of the system 's amplifer to the distribution voltage . At the distant
loudspeaker locations , a step - down transformer matches the speaker to the rated voltage of the line , so the speaker produces rated nominal output when the
line is at nominal voltage . Loudspeaker transformers commonly have multiple primary taps to adjust the volume at each speaker in steps .
</item 4>

<item 5>
Transformer types
However , they cost more to make , as winding requires more complex and slower equipment . They can be mounted by a bolt through the center , using washers and
rubber pads or by potting in resin . Autotransformer ( edit ) Main article : Autotransformer An autotransformer has one winding that is tapped at some point
along the winding . Voltage is applied across a portion of the winding , and a higher ( or lower ) voltage is produced across another portion of the same
winding . The equivalent power rating of the autotransfomer is lower than the actual load power rating . It is calculated by : load VA × ( Vin -- Vout ) / Vin .
For example , an auto transformer that adapts a 1000 VA load rated at 120 Volts to a 240 Volt supply has an equivalent rating of at least : 1,000 VA × ( 240V --
120V ) / 240V = 500VA . However , the actual rating ( shown on the tally plate ) must be at least 1000 VA .
</item 5>

<item 6>
Transformer types
Jump up ^ Philips PM3311 Oscilloscope service manual Section 6.2. 16 ( describing the switch mode power supply ) , `` The unregulated d.c. voltage is applied in
the form of pulses to a resonant transformer T1602 ... '' Jump up ^ `` Planar Transformer on a PCB '' Jump up ^ ANSI IEEE Standard C57. 12.00 General
Requirements for Liquid - Immersed Distribution , Power and Regulating Transformers , 2000 Jump up ^ page 9 Jump up ^ UNEP Chemicals ( 1999 ) . Guidelines for
the Identification of PCBs and Materials Containing PCBs ( PDF ) . United Nations Environment Programme . p. 2 . Retrieved 2007 - 11 - 07 . Jump up ^ ( 1 ) Jump
up ^ ( 2 ) Jump up ^ `` Measurement Canada Standard Dwg . No. 3400 D3 Delta Connected CTs '' ( PDF ) . MEASUREMENT CANADA . Retrieved 12 December 2012 .
</item 6>

<item 7>
Transformer types
RF transformer ( edit ) There are several types of transformer used in radio frequency ( RF ) work . Laminated steel is not suitable for RF . Air - core
transformer ( edit ) These are used for high frequency work . The lack of a core means very low inductance . All current excites current and induces secondary
voltage which is proportional to the mutual inductance . Such transformers may be nothing more than a few turns of wire soldered onto a printed circuit board .
Ferrite - core transformer ( edit ) Ferrite - core transformers are widely used in impedance matching transformers for RF , especially for baluns ( see below )
for TV and radio antennas . Many only have one or two turns . Transmission - line transformer ( edit ) For radio frequency use , transformers are sometimes made
from configurations of transmission line , sometimes bifilar or coaxial cable , wound around ferrite or other types of core . This style of transformer gives an
extremely wide bandwidth but only a limited number of ratios ( such as 1 : 9 , 1 : 4 or 1 : 2 ) can be achieved with this technique .
</item 7>

<item 8>
Transformer types
It acts then both as a voltage transformer and as a magnetic ballast . Other applications are short - circuit - proof extra-low voltage transformers for toys or
doorbell installations . Resonant transformer ( edit ) Further information : Resonant inductive coupling Further information : Tesla coil § Resonant transformer
A resonant transformer is a transformer in which one or both windings has a capacitor across it and functions as a tuned circuit . Used at radio frequencies ,
resonant transformers can function as high Q factor bandpass filters . The transformer windings have either air or ferrite cores and the bandwidth can be
adjusted by varying the coupling ( mutual inductance ) . One common form is the IF ( intermediate frequency ) transformer , used in superheterodyne radio
receivers . They are also used in radio transmitters . Resonant transformers are also used in electronic ballasts for gas discharge lamps , and high voltage
power supplies . They are also used in some types of switching power supplies . Here the short - circuit inductance value is an important parameter that
determines the resonance frequency of the resonant transformer .
</item 8>

<item 9>
Transformer types
They are mostly tuned transformers , containing a threaded ferrite slug that is screwed in or out to adjust IF tuning . The transformers are usually canned (
shielded ) for stability and to reduce interference . Audio transformer ( edit ) Two speaker - level audio transformers in a tube amplifier are seen on the left
. The power supply toroidal transformer is on right Five audio transformers for various line level purposes . The two black boxes on the left contain 1 : 1
transformers for splitting signals , balancing unbalanced signals , or isolating two different AC ground systems to eliminate buzz and hum . The two cylindrical
metal cases fit into octal sockets ; each one contains a 1 : 1 line transformer , the first is rated at 600 ohms , the second is rated at 15,000 ohms . On the
far right is a DI unit ; its 12 : 1 transformer ( with yellow insulation ) changes a high impedance unbalanced input to a low impedance balanced output . Audio
transformers are those specifically designed for use in audio circuits to carry audio signal .
</item 9>

<item 10>
Transformer types
The core material increases the inductance dramatically , thereby raising its Q factor . The cores of such transformers help improve performance at the lower
frequency end of the band . RF transformers sometimes used a third coil ( called a tickler winding ) to inject feedback into an earlier ( detector ) stage in
antique regenerative radio receivers . In RF and microwave systems , a quarter - wave impedance transformer provides a way of matching impedances between
circuits over a limited range of frequencies , using only a length of transmission line . The line may be coaxial cable , waveguide , stripline or
microstripline . Balun ( edit ) Main article : Balun Baluns are transformers designed specifically to connect between balanced ( non-grounded ) and unbalanced (
grounded ) circuits . These are sometimes made from configurations of transmission line and sometimes bifilar or coaxial cable and are similar to transmission
line transformers in construction and operation . Baluns can be designed to not only interface between balanced and unbalanced loads , but to additionally
provide impedance matching between those load types . IF transformer ( edit ) Ferrite - core transformers are widely used in ( intermediate frequency ) ( IF )
stages in superheterodyne radio receivers .
</item 10>

<item 11>
Transformer types
The epoxy protects the windings from dust and corrosive atmospheres . However , because the molds for casting the coils are only available in fixed sizes , the
design of the transformers is less flexible , which may make them more costly if customized features ( voltage , turns ratio , taps ) are required . Isolating
transformer ( edit ) An isolation transformer links two circuits magnetically , but provides no metallic conductive path between the circuits . An example
application would be in the power supply for medical equipment , when it is necessary to prevent any leakage from the AC power system into devices connected to
a patient . Special purpose isolation transformers may include shielding to prevent coupling of electromagnetic noise between circuits , or may have reinforced
insulation to withstand thousands of volts of potential difference between primary and secondary circuits . Instrument transformer ( edit ) Main article :
Instrument transformer Instrument transformers Instrument transformers are typically used to operate instruments from high voltage lines or high current
circuits , safely isolating measurement and control circuitry from the high voltages or currents . The primary winding of the transformer is connected to the
high voltage or high current circuit , and the meter or relay is connected to the secondary circuit .
</item 11>

<item 12>
Transformer types
This is a common method used in portable current measuring instruments but permanent installations use more economical types of current transformer . Voltage
transformer or potential transformer ( edit ) Voltage transformers ( VT ) , also called potential transformers ( PT ) , are a parallel connected type of
instrument transformer , used for metering and protection in high - voltage circuits or phasor phase shift isolation . They are designed to present negligible
load to the supply being measured and to have an accurate voltage ratio to enable accurate metering . A potential transformer may have several secondary
windings on the same core as a primary winding , for use in different metering or protection circuits . The primary may be connected phase to ground or phase to
phase . The secondary is usually grounded on one terminal . There are three primary types of voltage transformers ( VT ) : electromagnetic , capacitor , and
optical . The electromagnetic voltage transformer is a wire - wound transformer . The capacitor voltage transformer uses a capacitance potential divider and is
used at higher voltages due to a lower cost than an electromagnetic VT . An optical voltage transformer exploits the electrical properties of optical materials
. Measurement of high voltages is possible by the potential transformers .
</item 12>

<item 13>
Transformer types
Audio transformers are those specifically designed for use in audio circuits to carry audio signal . They can be used to block radio frequency interference or
the DC component of an audio signal , to split or combine audio signals , or to provide impedance matching between high impedance and low impedance circuits ,
such as between a high impedance tube ( valve ) amplifier output and a low impedance loudspeaker , or between a high impedance instrument output and the low
impedance input of a mixing console . Audio transformers that operate with loudspeaker voltages and current are larger than those that operate at microphone or
line level , which carry much less power . Bridge transformers connect 2 - wire and 4 - wire communication circuits . Being magnetic devices , audio
transformers are susceptible to external magnetic fields such as those generated by AC current - carrying conductors . `` Hum '' is a term commonly used to
describe unwanted signals originating from the `` mains '' power supply ( typically 50 or 60 Hz ) . Audio transformers used for low - level signals , such as
those from microphones , often include magnetic shielding to protect against extraneous magnetically coupled signals .
</item 13>

<item 14>
Transformer types
Applications : Intermediate frequency ( IF ) transformer in superheterodyne radio receiver Tank transformers in radio transmitters Tesla coil CCFL inverter
Oudin coil ( or Oudin resonator ; named after its inventor Paul Oudin ) D'Arsonval apparatus Ignition coil or induction coil used in the ignition system of a
petrol engine Electrical breakdown and insulation testing of high voltage equipment and cables . In the latter case , the transformer 's secondary is resonated
with the cable 's capacitance . Constant voltage transformer ( edit ) See also : Voltage regulator § Constant - voltage transformer By arranging particular
magnetic properties of a transformer core , and installing a ferro - resonant tank circuit ( a capacitor and an additional winding ) , a transformer can be
arranged to automatically keep the secondary winding voltage relatively constant for varying primary supply without additional circuitry or manual adjustment .
Ferro - resonant transformers run hotter than standard power transformers , because regulating action depends on core saturation , which reduces efficiency .
The output waveform is heavily distorted unless careful measures are taken to prevent this . Saturating transformers provide a simple rugged method to stabilize
an AC power supply .
</item 14>

<item 15>
Transformer types
Measurement of high voltages is possible by the potential transformers . Combined instrument transformer ( edit ) Combined instrument transformer A combined
instrument transformer encloses a current transformer and a voltage transformer in the same transformer . There are two main combined current and voltage
transformer designs : oil - paper insulated and SF insulated . One advantage of applying this solution is reduced substation footprint , due to reduced number
of transformers in a bay , supporting structures and connections as well as lower costs for civil works , transportation and installation . Pulse transformer (
edit ) Bothhand TS6121A pulse transformer A pulse transformer is a transformer that is optimised for transmitting rectangular electrical pulses ( that is ,
pulses with fast rise and fall times and a relatively constant amplitude ) . Small versions called signal types are used in digital logic and telecommunications
circuits , often for matching logic drivers to transmission lines . Medium - sized power versions are used in power - control circuits such as camera flash
controllers . Larger power versions are used in the electrical power distribution industry to interface low - voltage control circuitry to the high - voltage
gates of power semiconductors .
</item 15>

<item 16>
Transformer types
Loudspeaker transformers commonly have multiple primary taps to adjust the volume at each speaker in steps . Output transformer ( edit ) Valve ( tube )
amplifiers almost always use an output transformer to match the high load impedance requirement of the valves ( several kilohms ) to a low impedance speaker
Small signal transformer ( edit ) Moving coil phonograph cartridges produce a very small voltage . For this to be amplified with a reasonable signal - noise
ratio usually requires a transformer to convert the voltage to the range of the more common moving - magnet cartridges . Microphones may also be matched to
their load with a small transformer , which is mumetal shielded to minimise noise pickup . These transformers are less widely used today , as transistorized
buffers are now cheaper . Interstage and coupling transformers ( edit ) In a push -- pull amplifier , an inverted signal is required and can be obtained from a
transformer with a center - tapped winding , used to drive two active devices in opposite phase . These phase splitting transformers are not much used today .
Other types ( edit ) This section does not cite any sources . Please help improve this section by adding citations to reliable sources . Unsourced material may
be challenged and removed .
</item 16>

<item 17>
Transformer types
It can be seen as a power transformer exploiting rotating magnetic fields . The major advantage of the induction regulator is that unlike variacs , they are
practical for transformers over 5 kVA . Hence , such regulators find widespread use in high - voltage laboratories . Polyphase transformer ( edit ) A high -
voltage transformer being dismantled Cutaway view of a polyphase transformer For polyphase systems , multiple single - phase transformers can be used , or all
phases can be connected to a single polyphase transformer . For a three phase transformer , the three primary windings are connected together and the three
secondary windings are connected together . Examples of connections are wye - delta , delta - wye , delta - delta and wye - wye . A vector group indicates the
configuration of the windings and the phase angle difference between them . If a winding is connected to earth ( grounded ) , the earth connection point is
usually the center point of a wye winding . If the secondary is a delta winding , the ground may be connected to a center tap on one winding ( high leg delta )
or one phase may be grounded ( corner grounded delta ) . A special purpose polyphase transformer is the zigzag transformer .
</item 17>

<item 18>
Transformer types
1 Constant voltage transformer 1.12 Ferrite core 1.12. 1 Planar transformer 1.13 Oil cooled transformer 1.14 Cast resin transformer 1.15 Isolating transformer 2
Instrument transformer 2.1 Current transformer 2.2 Voltage transformer or potential transformer 2.3 Combined instrument transformer 3 Pulse transformer 4 RF
transformer 4.1 Air - core transformer 4.2 Ferrite - core transformer 4.3 Transmission - line transformer 4.4 Balun 5 IF transformer 6 Audio transformer 6.1
Loudspeaker transformer 6.2 Output transformer 6.3 Small signal transformer 6.4 Interstage and coupling transformers 7 Other types 7.1 Transactor 7.2 Hedgehog
7.3 Variometer and variocoupler 7.4 Rotary transformer 7.5 Variable differential transformer 7.6 Resolver and synchro 8 See also 9 References Power transformers
( edit ) Laminated core ( edit ) Laminated core transformer This is the most common type of transformer , widely used in electric power transmission and
appliances to convert mains voltage to low voltage to power electronic devices .
</item 18>

<item 19>
Transformer types
Instrument transformers may also be used as an isolation transformer so that secondary quantities may be used without affecting the primary circuitry . Terminal
identifications ( either alphanumeric such as H , X , Y , etc. or a colored spot or dot impressed in the case ) indicate one end of each winding , indicating
the same instantaneous polarity and phase between windings . This applies to both types of instrument transformers . Correct identification of terminals and
wiring is essential for proper operation of metering and protective relay instrumentation . Current transformer ( edit ) Main article : Current transformer
Current transformers used in metering equipment for three - phase 400 ampere electricity supply A current transformer ( CT ) is a series connected measurement
device designed to provide a current in its secondary coil proportional to the current flowing in its primary . Current transformers are commonly used in
metering and protective relays in the electrical power industry . Current transformers are often constructed by passing a single primary turn ( either an
insulated cable or an uninsulated bus bar ) through a well - insulated toroidal core wrapped with many turns of wire . The CT is typically described by its
current ratio from primary to secondary .
</item 19>

<item 20>
Transformer types
Variable - frequency transformer ( edit ) Main article : Variable - frequency transformer A variable - frequency transformer is a specialized three - phase
power transformer which allows the phase relationship between the input and output windings to be continuously adjusted by rotating one half . They are used to
interconnect electrical grids with the same nominal frequency but without synchronous phase coordination . Leakage or stray field transformers ( edit ) Leakage
transformer A leakage transformer , also called a stray - field transformer , has a significantly higher leakage inductance than other transformers , sometimes
increased by a magnetic bypass or shunt in its core between primary and secondary , which is sometimes adjustable with a set screw . This provides a transformer
with an inherent current limitation due to the loose coupling between its primary and the secondary windings . In this case , it is short - circuit inductance
which is actually acting as a current limiting parameter . The output and input currents are low enough to prevent thermal overload under all load conditions --
even if the secondary is shorted . Uses ( edit ) Leakage transformers are used for arc welding and high voltage discharge lamps ( neon lights and cold cathode
fluorescent lamps , which are series connected up to 7.5 kV AC ) .
</item 20>
=== END ITEM id=c0f032c0a0a8bfdf ===

=== ITEM id=9b783d39517cf908 ===
Gold sentences and facts:
Sentence 0: Henry Louis Mencken (September 12, 1880 – January 29, 1956) was an American journalist, satirist, cultural critic and scholar of American English.
  Fact 0.0: Henry Louis Mencken lived from September 12, 1880 to January 29, 1956.
  Fact 0.1: Henry Louis Mencken was an American journalist.
  Fact 0.2: Henry Louis Mencken was an American satirist.
  Fact 0.3: Henry Louis Mencken was an American cultural critic.
  Fact 0.4: Henry Louis Mencken was a scholar of American English.
Sentence 1: Albert Camus (] ; 7 November 1913 – 4 January 1960) was a French philosopher, author, and journalist.
  Fact 1.0: Albert Camus lived from 7 November 1913 to 4 January 1960.
  Fact 1.1: Albert Camus was a French philosopher.
  Fact 1.2: Albert Camus was an author.
  Fact 1.3: Albert Camus was a journalist.

Retrieved items:
<item 1>
The Guest
"The Guest" (French: "L'Hôte" ) is a short story by the French writer Albert Camus.

 It was first published in 1957 as part of a collection entitled "Exile and the Kingdom" ("L'exil et le royaume").

 The French title "L'Hôte" translates into both "the guest" and "the host" which ties back to the relationship between the main characters of the story.

 Camus employs this short tale to reflect upon issues raised by the political situation in French North Africa.

 In particular, he explores the problem of refusing to take sides in the colonial conflict in Algeria, something that mirrors Camus' own non-aligned stance
which he had set out in his Nobel Prize acceptance speech.
</item 1>

<item 2>
Reflections on the Guillotine
"Reflections on the Guillotine" is an extended essay written in 1957 by Albert Camus.

 In the essay Camus takes an uncompromising position for the abolition of the death penalty.

 Camus's view is similar to that of Cesare Beccaria and the Marquis de Sade, the latter having also argued that murder premeditated and carried out by the state
was the worst kind.

 Camus states that he does not base his argument on sympathy for the convicted but on logical grounds and on proven statistics.

 Camus also argues that capital punishment is an easy option for the government where remedy and reform may be possible.
</item 2>

<item 3>
The Stranger (novel)
L’Étranger (The Outsider [UK], or The Stranger [US]) is a 1942 novel by French author Albert Camus.

 Its theme and outlook are often cited as examples of Camus' philosophy of the absurd and existentialism, though Camus personally rejected the latter label.
</item 3>

<item 4>
Stanley Bing
Stanley Bing is the pen name of Gil Schwartz (born May 20, 1951 in New York, NY), a business humorist and novelist.

 He has written a column for "Fortune" magazine for more than twenty years, after having spent a decade at "Esquire".

 He is the author of thirteen books including "What Would Machiavelli Do?"

 and "The Curriculum", a satirical textbook for a business school that also offers lessons on the Web.

 Schwartz is the senior executive vice president of corporate communications and Chief Communications Officer for CBS.
</item 4>

<item 5>
Chicago: City on the Make
Chicago: City on the Make is an essay by Nelson Algren published in 1951.

 Initially greeted with scorn by critics and newspaper editors in the city of its gaze (The "Chicago Daily News" famously called it a "Case for Ra(n)t
Control"), it is now widely regarded by scholars as the definitive prose portrait of the city of Chicago, although it has never rivaled the literary status of
Carl Sandburg's 1916 poem "Chicago."

 Algren leans heavily on the imagery and themes developed by Sandburg, to whom Algren dedicated the book.

 Curiously, he also quietly leans upon a poem about New York called "The City" by Ben Maddow, from whom Algren lifted powerful images of urban life.

 Subsequent portraits of Chicago, such as Studs Terkel's 1985 "Chicago", have likewise leaned heavily upon Algren's work.
</item 5>

<item 6>
Andrew Benjamin
Andrew Benjamin (born 1952, Australia) is an Australian philosopher.

 Currently he holds two academic posts: Distinguished Professor of Philosophy and the Humanities at Kingston University, London and Professor of Philosophy and
Jewish Thought in the Department of Philosophy and the Australian Centre for Jewish Civilization at Monash University, Melbourne, Australia.

 Benjamin first came to critical attention with his writings in continental philosophy, writing articles and editing books on the thinking of Martin Heidegger,
Theodor Adorno, Walter Benjamin, Julia Kristeva and Jean-François Lyotard.

 Benjamin has become involved in the field of architecture, to the extent that he has also taught in various schools of architecture in UK, US and Australia.
</item 6>

<item 7>
William H. Gass
William Howard Gass (born July 30, 1924) is an American novelist, short-story writer, essayist, critic, and former philosophy professor.

 He has written three novels, three collections of short stories, a collection of novellas, and seven volumes of essays, three of which have won National Book
Critics Circle Award prizes and one of which, "A Temple of Texts" (2006), won the Truman Capote Award for Literary Criticism.

 His 1995 novel "The Tunnel" received the American Book Award.

 His 2013 novel "Middle C" won the 2015 William Dean Howells Medal.
</item 7>

<item 8>
Oswalt Kolle
Oswalt Kolle (2 October 1928, Kiel – 24 September 2010, Amsterdam) was a German sex educator, who became famous during the late 1960s and early 1970s for his
numerous pioneering books and films on human sexuality.

 His work was translated into all major languages, while his films found an audience of 140 million worldwide.

 In his 1997 book "Open to Both Sides" he came out as bisexual.

 He was awarded the Magnus Hirschfeld Medal in 2000.
</item 8>

<item 9>
Herbert Lottman
Herbert Lottman (August 16, 1927, Brooklyn - August 27, 2014, Paris) was an American author who specialized in writing biographies on French subjects.

 An influential biographer, he published 17 biographies, 15 of which were related to French culture, commerce, or politics; including works on Albert Camus,
Colette, Gustave Flaubert, Henri Philippe Pétain, Jules Verne, and the Rothschild banking family of France.

 He wrote that, just before dying, Albert Camus was pledged to marry.

 Camus's estate tried to block his book, partly because of this controversial statement.
</item 9>

<item 10>
The Journalist and the Murderer
The Journalist and the Murderer is a study by Janet Malcolm about the ethics of journalism, published by Alfred A. Knopf/Random House in 1990.

 It is an examination of the professional choices that shape a work of non-fiction, as well as a rumination on the morality that underpins the journalistic
enterprise.

 The journalist in question is Joe McGinniss; the murderer is the former Special Forces captain Dr. Jeffrey R. MacDonald, who became the subject of McGinniss'
1983 book "Fatal Vision".
</item 10>

<item 11>
Donald Allen
Donald Merriam Allen (Iowa, 1912 – San Francisco, August 29, 2004) was an influential editor, publisher, and translator of contemporary American literature.

 He is perhaps best known for his project "The New American Poetry 1945-1960" (1960), among the several important anthologies of contemporary American
innovative writing he made available to the public.

 Allen began his working life as a Japanese translator within the US military, serving in WWII.

 After his military service, Allen became an editor at Grove Press, where he worked for sixteen years.

 He was one of the first translators of the Romanian-French Absurdist playwright Eugène Ionesco, and Allen's 1958 volume "Four Plays of Eugène Ionesco" helped
to introduce the playwright to American audiences in the 1960s.
</item 11>

<item 12>
The Fall (Camus novel)
The Fall (French: La Chute ) is a philosophical novel by Albert Camus.

 First published in 1956, it is his last complete work of fiction.

 Set in Amsterdam, "The Fall" consists of a series of dramatic monologues by the self-proclaimed "judge-penitent" Jean-Baptiste Clamence, as he reflects upon
his life to a stranger.

 In what amounts to a confession, Clamence tells of his success as a wealthy Parisian defense lawyer who was highly respected by his colleagues; his crisis, and
his ultimate "fall" from grace, was meant to invoke, in secular terms, The Fall of Man in the Garden of Eden.

 "The Fall" explores themes of innocence, imprisonment, non-existence, and truth.

 In a eulogy to Albert Camus, existentialist philosopher Jean-Paul Sartre described the novel as "perhaps the most beautiful and the least understood" of Camus'
books.
</item 12>

<item 13>
Marcel J. Melançon
Marcel J. Mélançon is a Canadian philosopher and scientist.

 He was born in Saint-Barnabé, Quebec, in 1938, and is mostly known for his book on the French philosopher Albert Camus "Albert Camus, An Analysis of his
thought" (Albert Camus.

 Analyse de sa pensée).

 He has mostly worked together with the biologist Richard D. Lambert.
</item 13>

<item 14>
Michael Herr
Michael David Herr (April 13, 1940 – June 23, 2016) was an American writer and war correspondent, known as the author of "Dispatches" (1977), a memoir of his
time as a correspondent for "Esquire magazine" (1967–1969) during the Vietnam War.

 The book was called the best "to have been written about the Vietnam War" by "The New York Times Book Review"; novelist John le Carré called it "the best book
I have ever read on men and war in our time."

 Herr later was credited with pioneering the literary genre of the nonfiction novel, along with authors such as Truman Capote, Norman Mailer, and Tom Wolfe.
</item 14>

<item 15>
Albert Camus
Albert Camus (] ; 7 November 1913 – 4 January 1960) was a French philosopher, author, and journalist.

 His views contributed to the rise of the philosophy known as absurdism.

 He wrote in his essay "The Rebel" that his whole life was devoted to opposing the philosophy of nihilism while still delving deeply into individual freedom.

 He won the Nobel Prize in Literature in 1957.
</item 15>

<item 16>
H. L. Mencken
Henry Louis Mencken (September 12, 1880 – January 29, 1956) was an American journalist, satirist, cultural critic and scholar of American English.

 Known as the "Sage of Baltimore", he is regarded as one of the most influential American writers and prose stylists of the first half of the twentieth century.

 He commented widely on the social scene, literature, music, prominent politicians and contemporary movements.

 His satirical reporting on the Scopes trial, which he dubbed the "Monkey Trial", also gained him attention.
</item 16>

<item 17>
The Rebel (book)
The Rebel (French: "L'Homme révolté" ) is a 1951 book-length essay by Albert Camus, which treats both the metaphysical and the historical development of
rebellion and revolution in societies, especially Western Europe.

 Camus relates writers and artists as diverse as Epicurus and Lucretius, Marquis de Sade, Georg Wilhelm Friedrich Hegel, Fyodor Dostoyevsky, Friedrich
Nietzsche, Max Stirner, André Breton, and others in an integrated, historical portrait of man in revolt.

 Examining both rebellion and revolt, which may be seen as the same phenomenon in personal and social frames, Camus examines several 'countercultural' figures
and movements from the history of Western thought and art, noting the importance of each in the overall development of revolutionary thought and philosophy.
</item 17>

<item 18>
Bernard Malamud
Bernard Malamud (April 26, 1914 – March 18, 1986) was an American novelist and short story writer.

 Along with Saul Bellow and Philip Roth, he was one of the best known American Jewish authors of the 20th century.

 His baseball novel, "The Natural", was adapted into a 1984 film starring Robert Redford.

 His 1966 novel "The Fixer" (also filmed), about antisemitism in Tsarist Russia, won both the National Book Award and the Pulitzer Prize.
</item 18>

<item 19>
Leonard Cohen
Leonard Norman Cohen {'1': ", '2': ", '3': ", '4': "} (September 21, 1934 – November 7, 2016) was a Canadian singer, songwriter, musician, poet, novelist, and
painter.

 His work explored religion, politics, isolation, sexuality, and personal relationships.

 Cohen was inducted into the Canadian Music Hall of Fame, the Canadian Songwriters Hall of Fame, and the Rock and Roll Hall of Fame.

 He was a Companion of the Order of Canada, the nation's highest civilian honor.

 In 2011, Cohen received one of the Prince of Asturias Awards for literature and the ninth Glenn Gould Prize.
</item 19>

<item 20>
The American Mercury
The American Mercury was an American magazine published from 1924 to 1981.

 It was founded as the brainchild of H. L. Mencken and drama critic George Jean Nathan.

 The magazine featured writing by some of the most important writers in the United States through the 1920s and 1930s.

 After a change in ownership in the 1940s, the magazine attracted conservative writers.

 A second change in ownership a decade later turned the magazine into a virulently anti-Semitic publication.

 It was published monthly in New York City.

 The magazine went out of business in 1981, having spent the last 25 years of its existence in decline and controversy.
</item 20>
=== END ITEM id=9b783d39517cf908 ===
