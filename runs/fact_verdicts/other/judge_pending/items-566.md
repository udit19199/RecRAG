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

=== ITEM id=726ebde31676edb1 ===
Gold sentences and facts:
Sentence 0: Gina Tognoni / toʊnˈjoʊni / ( born November 28 , 1973 ) is an American actress , best known for her work with American daytime soap operas . Her most notable performances include Kelly Cramer on One Life to Live and Dinah Marler on Guiding Light . She is currently starring as Phyllis Summers on The Young and the Restless .
  Fact 0.0: Gina Tognoni was born on November 28, 1973.
  Fact 0.1: Gina Tognoni is an American actress.
  Fact 0.2: Gina Tognoni is best known for her work with American daytime soap operas.
  Fact 0.3: Gina Tognoni's most notable performances include Kelly Cramer on One Life to Live.
  Fact 0.4: Gina Tognoni's most notable performances include Dinah Marler on Guiding Light.
  Fact 0.5: Gina Tognoni is currently starring as Phyllis Summers on The Young and the Restless.
Sentence 1: Gina Tognoni ( 1973 - 11 - 28 ) November 28 , 1973 ( age 44 ) St. Louis , Missouri , U.S. Occupation Actress businesswoman Years active 1995 -- present Television Guiding Light ( 2004 -- 2009 ) One Life to Live ( 1995 -- 2001 , 2002 , 2010 -- 2011 ) The Young and the Restless ( 2014 -- present ) Spouse ( s ) Joseph Chiarello ( m . 2009 )
  Fact 1.0: Gina Tognoni was born on November 28, 1973.
  Fact 1.1: Gina Tognoni is age 44.
  Fact 1.2: Gina Tognoni was born in St. Louis, Missouri, U.S.
  Fact 1.3: Gina Tognoni's occupations are actress and businesswoman.
  Fact 1.4: Gina Tognoni's years active are 1995 to present.
  Fact 1.5: Gina Tognoni was on Guiding Light from 2004 to 2009.
  Fact 1.6: Gina Tognoni was on One Life to Live from 1995 to 2001, in 2002, and from 2010 to 2011.
  Fact 1.7: Gina Tognoni was on The Young and the Restless from 2014 to present.
  Fact 1.8: Gina Tognoni's spouse is Joseph Chiarello.
  Fact 1.9: Gina Tognoni married Joseph Chiarello in 2009.

Retrieved items:
<item 1>
Sheila Carter
Unsourced material may be challenged and removed . ( September 2013 ) ( Learn how and when to remove this template message ) This article 's plot summary may be
too long or excessively detailed . Please help improve it by removing unnecessary details and making it more concise . ( September 2013 ) ( Learn how and when
to remove this template message ) 1990 -- 92 ( edit ) Sheila was introduced on The Young and the Restless in 1990 as she relocated to Genoa City from Michigan .
Sheila was a nurse who worked at Genoa City Memorial Hospital and immediately fell in love with the married Dr. Scott Grainger . Her feelings for Scott quickly
turned from infatuation to obsession . In order to steal him away from his wife Lauren Fenmore , Sheila drugged him and had sex with him , resulting in a
pregnancy . At the same time Lauren also became pregnant by Scott but did n't tell him . When the truth about the father of Sheila 's baby came out , Scott felt
obligated , so he thus divorced Lauren and married Sheila .
</item 1>

<item 2>
Gina Tognoni
She is currently starring as Phyllis Summers on The Young and the Restless . Contents ( hide ) 1 Career 2 Personal life 3 Filmography 4 Awards and nominations 5
References 6 External links Career ( edit ) Tognoni is known for her roles on daytime television soap operas . In 1995 , she made her soap debut as Kelly Cramer
in ABC 's One Life to Live . She appeared on the show until 2001 . In April 2001 , it was announced that Tognoni , after six years with the show , had decided
not to renew her contract with the series . Tognoni returned to daytime television as Dinah Marler on CBS 's Guiding Light in July 2004 , and won her first
Daytime Emmy Award for Outstanding Supporting Actress in a Drama Series in 2006 for her work on the show . In 2007 , she was nominated again in the same
category but lost to Genie Francis . She won her second Emmy in 2008 , becoming only the second actress to be a repeat winner in the Supporting Actress category
.
</item 2>

<item 3>
Gina Tognoni
Gina Tognoni - wikipedia Gina Tognoni Jump to : navigation , search Gina Tognoni ( 1973 - 11 - 28 ) November 28 , 1973 ( age 44 ) St. Louis , Missouri , U.S.
Occupation Actress businesswoman Years active 1995 -- present Television Guiding Light ( 2004 -- 2009 ) One Life to Live ( 1995 -- 2001 , 2002 , 2010 -- 2011 )
The Young and the Restless ( 2014 -- present ) Spouse ( s ) Joseph Chiarello ( m . 2009 ) Gina Tognoni / toʊnˈjoʊni / ( born November 28 , 1973 ) is an American
actress , best known for her work with American daytime soap operas . Her most notable performances include Kelly Cramer on One Life to Live and Dinah Marler on
Guiding Light . She is currently starring as Phyllis Summers on The Young and the Restless .
</item 3>

<item 4>
Sheila Carter
CBS.com . Retrieved 16 September 2012 . Jump up ^ `` The Young and the Restless : Wednesday , 11th January 2006 '' . CBS.com . Retrieved 16 September 2012 .
Jump up ^ `` The Young and the Restless : Thursday , 28th December 2006 '' . CBS.com . Retrieved 16 September 2012 . Jump up ^ `` Michelle Stafford Playing
Sheila Carter on The Young and the Restless '' . She Knows Soaps . Retrieved 16 September 2012 . Jump up ^ Kimberlin Brown ( 2007 ) . KB Interview Nov 2007 .
KOUS News . Retrieved 16 September 2012 . Jump up ^ `` The Young and the Restless : Friday , 9th February 2007 '' . CBS.com . Retrieved 16 September 2012 . Jump
up ^ Kerr , Luke ( 28 August 2009 ) . `` Could Kimberlin Brown Return to B&B ? '' . Daytime Confidential . Retrieved 16 September 2012 .
</item 4>

<item 5>
Sheila Carter
and Colleen Daniel and Lily Devon and Hilary `` Nadia 's Theme '' ( hide ) The Young and the Restless characters Present and future characters Ashley Abbott
Billy Abbott Jack Abbott Jill Abbott John Abbott Johnny Abbott Traci Abbott Cane Ashby Charlie Ashby Mattie Ashby Sam Ashby Lily Winters Colin Atkinson Fenmore
Baldwin Michael Baldwin Gloria Abbott Bardwell Jeffrey Bardwell Christine Blair Mariah Copeland Hilary Curtis Lauren Fenmore Kevin Fisher Scotty Grainger Devon
Hamilton Reed Hellstrom Anita Lawson Dina Mergeron Chloe Mitchell Leslie Michaelson Abby Newman Chelsea Lawson Christian Newman Connor Newman Faith Newman Katie
Newman Nicholas Newman Nikki Newman Noah Newman Sharon Newman Summer Newman Victor Newman Victoria Newman Stitch Rayburn Barton Shelby Phyllis Summers Esther
Valentine Paul Williams Neil Winters ( hide ) Past characters Kyle Abbott Kelly Andrews Genevieve Atkinson Avery Bailey Clark Eden Baldwin Isabella Braña
Mackenzie Browning Brad Carlton Colleen Carlton Daisy Carter Sheila Carter Chance Chancellor Katherine Chancellor Joe Clark Matt Clark Greg Foster Dr. Snapper
Foster Sam Gibson Diego Guittierez Nathan Hastings Jana Hawkes J.T.
</item 5>

<item 6>
Sheila Carter
After Lauren arrived she was tied up , and Sheila flees with Phyllis and babies Fen and Summer as hostages . By this time , Michael arrives at the warehouse and
frees Paul and Maggie , the latter being taken to the hospital . Posing as an elderly woman named Betsy , Sheila takes Phyllis , Summer , and Fen to a nearby
retirement home to hide out . After learning of their location , Lauren goes to that home carrying a gun in her purse . Following a tip from a neighbor , Lauren
finds Sheila 's apartment and forces her way inside . Sheila and Phyllis then argue over who is who , and Lauren screams at them to stop . Sheila then runs to
grab baby Summer in order to use her as a shield against Lauren ; Phyllis tells Lauren to point the gun at her to protect her daughter , and a frightened Lauren
, realizing the real Phyllis would never put her daughter in the line of fire , turns to Sheila and shoots her . Sheila is then declared dead at the scene .
2010 , 2012 ( edit ) In 2010 , Sarah Smythe , Sheila Carter 's sister , arrives in town .
</item 6>

<item 7>
Sheila Carter
Having herself had plastic surgery to resemble Lauren , Sarah holds both Phyllis and Lauren responsible for her sister 's death . Sarah devises a plan with
Daisy Carter and Ryder Callahan , Sheila 's twins with Tom Fisher , to take over Lauren 's life and riches . The plan fails , with Lauren shooting and killing
Sarah in self - defense to Sarah 's attempt to fire her gun at Phyllis . In 2012 , a woman claiming to be Daisy 's mother checks her out of a mental institution
, signing the name `` Sheila Carter '' on the release form . Michael has said signature analyzed to see if it fits Sheila 's handwriting , and results turn out
to be inconclusive . 2017 -- ( edit ) Sheila ( Brown ) returns to Los Angeles in June 2017 . When she attempts to leave Katie Logan ( Heather Tom ) 's home
without being noticed , Quinn Forrester ( Rena Sofer ) hears her leaving , immediately asking who she is . Introducing herself as a friend of the Logan family ,
Sheila reveals herself to Katie , making for her assistance in making amends with those she had wronged in Los Angeles .
</item 7>

<item 8>
Sheila Carter is a villain in CBS’s *The Young and the Restless* and *The Bold and the Beautiful*, created by William J. Bell and introduced in 1990. Kimberlin
Brown played her in multiple runs through 2006; Michelle Stafford took over after Sheila’s plastic surgery made her resemble Phyllis Summers. Brown returned in
2017. Sheila’s long-running feud with Lauren Fenmore includes repeated attempts to kill her; she has also clashed with several Forrester
</item 8>

<item 9>
Sheila Carter is a continuing character on *The Young and the Restless*, first appearing in May 1990. Kimberlin Brown has played her since 1990, with Michelle
Stafford portraying her in 2006–07. Sheila has appeared in several stints and crossed over to *The Bold and the Beautiful*. Known by numerous aliases, she has
worked as a waitress, executive assistant, and nurse. Her family includes mother Molly, sister Sarah Smythe, and husband Scott Grainger Sr
</item 9>

<item 10>
Sheila Carter
Despite being a regular cast member on The Bold and the Beautiful , Brown returned to The Young and the Restless for several guest appearances beginning on
October 27 , 1992 . Brown departed on November 5 , 1992 , and reappeared for one episode on December 23 , 1992 . She continued making appearance from January 7
to 14 , 1993 , February 19 , 1993 , to March 2 , 1993 , October 11 , 1993 , October 19 to 27 , 1993 , January 12 , 1994 , and February 28 , 1995 , until March 2
, 1995 . In July 2005 , after a 10 - year absence from The Young and the Restless , it was announced that Brown was to reprise the role . At the time , Brown
had been appearing on ABC 's One Life to Live as Paige Miller , and Brown reportedly opted to leave the role when ABC was unable to match the financial terms of
a contract offered to her by CBS . She returned on August 5 , 2005 , and her run ended on January 11 , 2006 .
</item 10>

<item 11>
Gina Tognoni (born November 28, 1973, in St. Louis) is an American actress and businesswoman known for daytime soap operas. She debuted as Kelly Cramer on *One
Life to Live* (1995), later played Dinah Marler on *Guiding Light* (2004–09), and joined *The Young and the Restless* as Phyllis Summers in 2014. She won two
Daytime Emmys for supporting actress (
</item 11>

<item 12>
Sheila Carter
She then uses crutches to walk , has a seat and asks him for a new face . Months later : it is revealed that Sheila Carter is still alive , had plastic surgery
to look like Phyllis Summers Newman ( Michelle Stafford ) , and that Paul Williams had been hiding the fact that he had been keeping her locked in a cage she
had constructed in an abandoned warehouse . Ultimately , Sheila is determined to escape and take Phyllis 's place in order to infiltrate Michael and Lauren 's
lives . Sheila is accidentally freed from the prison she created for Lauren by Maggie Sullivan , Paul 's girlfriend . After acting as a kidnap victim and
pleading for Maggie 's help , Maggie sets her free but Sheila chokes her unconscious , steals her gun , and then shoots her , but Maggie survives . Subsequently
, Paul returns to the warehouse only to be ambushed by Sheila who imprisons both Paul and Maggie in that cage . Sheila then went to Phyllis ' , tied her up and
waited for Lauren and baby Fen to arrive while taunting Phyllis about how great it would be to take over her life with her husband Nicholas Newman ( Joshua
Morrow ) and her baby Summer .
</item 12>

<item 13>
Gina Tognoni
( 2009 - 06 - 08 ) . `` Gina Tognoni close to deciding on her post-GL career '' . SoapCentral . Retrieved June 28 , 2012 . Jump up ^ `` AMC and OLTL Canceled ''
. Soap Opera Digest . Soapoperadigest.com. 2011 - 04 - 14 . Retrieved June 28 , 2012 . Jump up ^ Kroll , Dan J. ( 2011 - 06 - 07 ) . `` Gina Tognoni , Tom
Degnan exiting OLTL this summer '' . SoapCentral . Retrieved June 28 , 2012 . Jump up ^ Fairman , Michael ( 2011 - 05 - 31 ) . `` Is Gina Tognoni headed out of
One Life to Live early ? '' . Michael Fairman On - Air On - Soaps . Retrieved June 28 , 2012 . Jump up ^ SOD ( May 22 , 2014 ) . `` GINA TOGNONI IS Y&R 'S NEW
PHYLLIS ! '' . Soap Opera Digest .
</item 13>

<item 14>
Kimberlin Brown said Sheila was “hiding out” in North Carolina playing golf while Brown recovered from a car accident, but assured fans Sheila would return. In
June 2017, Brown reprised Sheila on *The Bold and the Beautiful* under a one-year deal, crossing over from *The Young and the Restless*. CBS highlighted
Sheila’s past seduction of another woman’s husband and child-stealing. Brown said viewers enjoy Sheila and Lauren’s “cat fights” as a form of
</item 14>

<item 15>
Sheila Carter
( 1991 -- 92 ) Eric Forrester ( 1993 -- 95 ) James Warwick ( 1997 -- 98 ) Sons Ryder Callahan Daughters Mary Carter Warwick Diana Carter Daisy Carter
Granddaughters Lucy Romalotti Sheila Carter is a fictional character from The Young and the Restless and The Bold and the Beautiful , American soap operas on
the CBS network . Created by William J. Bell , the role was introduced in 1990 -- by Edward J. Scott -- under the portrayal of Kimberlin Brown , who portrayed
the role for many intervals on both soaps until 2006 . That same year , Michelle Stafford took over the role , after Sheila had plastic surgery to look like
Phyllis Summers . Brown returned to the role of Sheila on The Bold and the Beautiful , beginning on June 9 , 2017 . Sheila is known as a villain . A significant
portion of Sheila 's history on both soaps revolves around her long - running conflict with Lauren Fenmore , whom she has attempted to kill on multiple
occasions .
</item 15>

<item 16>
Sheila Carter
She has also had conflicts with Stephanie Forrester , Maggie Forrester , Amber Moore , Taylor Hayes , Brooke Logan , Phyllis Summers and Quinn Fuller . Contents
( hide ) 1 Casting and creation 2 Development 3 Storylines 3.1 1990 -- 92 3.2 1992 -- 98 3.3 2002 -- 03 3.4 2005 -- 07 3.5 2010 , 2012 3.6 2017 -- 4 Critical
reception 5 References 6 External links Casting and creation ( edit ) The role was portrayed by Kimberlin Brown for a total of 16 years . Her first run was on
The Young and the Restless from May 1990 to May 20 , 1992 , when the character crossed over to The Bold and the Beautiful from May 21 , 1992 , to October 2 ,
1998 , again from May 24 to November 5 , 2002 , and again finally from September 26 to October 10 , 2003 .
</item 16>

<item 17>
Sheila Carter debuted on *The Young and the Restless* in 1990, becoming obsessed with married doctor Scott Grainger. She drugged him, became pregnant, and
married him after he divorced Lauren Fenmore. In 1992, Sheila moved to Los Angeles and joined *The Bold and the Beautiful*, manipulating her way into the
Forrester family as company nurse and nanny. She became engaged to Eric Forrester, clashed with his ex-wives, and grew close to Brooke
</item 17>

<item 18>
Sheila Carter
Sheila continues to insinuate herself into Eric 's life , faking a concussion after a catfight with Quinn to manipulate Eric into letting her stay in the
Forrester mansion . Sheila blackmails her ex-husband , James Warwick , into lying about the severity of her condition . Critical reception ( edit ) Sheila is
often considered to be one of the most popular villains in daytime . Kimberlin Brown was nominated for a Daytime Emmy in the role as Outstanding Supporting
Actress in 1993 . With the global success of The Bold and the Beautiful , Sheila is arguably the most recognisable soap opera villain in the world . References
( edit ) ^ Jump up to : `` About Y&R : Who 's Who in Los Angeles - Sheila Carter '' . SoapCental . Retrieved 16 September 2012 . ^ Jump up to : Kroll , Dan J. (
9 July 2005 ) . `` Y&R confirms the return of Kimberlin Brown '' . SoapCentral . Retrieved 16 September 2012 . Jump up ^ `` The Young and the Restless : Friday
, 5th August 2005 '' . CBS.com .
</item 18>

<item 19>
Sheila Carter
Sheila Carter - Wikipedia Sheila Carter Jump to : navigation , search Sheila Carter Kimberlin Brown as Sheila Carter The Young and the Restless character
Portrayed by Kimberlin Brown ( 1990 -- ) Michelle Stafford ( 2006 -- 07 ) Duration 1990 -- 98 2002 -- 03 2005 -- 07 2017 -- First appearance May 1990 Created by
William J. Bell Introduced by Edward J. Scott ( 1990 , 1992 -- 95 ) Lee Phillip Bell ( 1992 ) Bradley Bell ( 2002 -- 03 ) John F. Smith ( 2005 ) Lynn Marie
Latham and Josh Griffith ( 2006 ) Bradley Bell and Michael Minnis ( 2017 ) Crossover appearances The Bold and the Beautiful Classification Present ; regular
Profile Other names Sheila Grainger Sheila Forrester Sheila Warwick Sybil Weller Sheila Lovejoy Brenda Harris Jennifer Mitchell Phyllis Newman Betsy Occupation
Waitress Executive assistant Nurse Residence Los Angeles , California Michelle Stafford as Sheila Carter ( show ) Family Family Carter Mother Molly Carter
Sisters Sarah Smythe Husband Scott Grainger , Sr.
</item 19>

<item 20>
Sheila Carter
However , that December , the character returned , though not portrayed by Brown , but by Michelle Stafford , who in addition portrayed Phyllis Summers . For
the reason of Brown not returning to the role , the actress said : `` I had a bad accident last year , and when they wanted me back in November , I really could
n't go at that time , and that 's why I came back looking like somebody else . '' Stafford only portrayed the role for two months until February 9 , 2007 , when
Sheila was shot by her longtime enemy Lauren Fenmore and presumed dead . In 2009 , reports speculated that Brown would reprise the role again on The Bold and
the Beautiful , which was followed by more rumors speculating a return to The Young and the Restless . `` I actually got a call from ( B&B head writer and
executive producer ) Brad Bell a while back asking if I 'd be interested in coming back , and I said , ' Sure ! ' The thing with daytime is that the storylines
are ( written ) so far in advance , you just never know when ( you might be needed ) , '' Brown said at the time .
</item 20>
=== END ITEM id=726ebde31676edb1 ===

=== ITEM id=12cb9a0d239a0cc4 ===
Gold sentences and facts:
Sentence 0: Alan Crosland (August 10, 1894 – July 16, 1936) was an American stage actor and film director.
  Fact 0.0: Alan Crosland was born on August 10, 1894.
  Fact 0.1: Alan Crosland died on July 16, 1936.
  Fact 0.2: Alan Crosland was an American stage actor.
  Fact 0.3: Alan Crosland was an American film director.
Sentence 1: Kurt Voss (born Kurt Christopher Peter Wössner) is an American film director, screenwriter and musician-songwriter.
  Fact 1.0: Kurt Voss was born Kurt Christopher Peter Wössner.
  Fact 1.1: Kurt Voss is an American film director.
  Fact 1.2: Kurt Voss is an American screenwriter.
  Fact 1.3: Kurt Voss is an American musician-songwriter.

Retrieved items:
<item 1>
Contraband (1925 film)
Contraband is a lost 1925 silent film produced by Famous Players-Lasky and distributed by Paramount Pictures.

 Alan Crosland directed and Lois Wilson stars.

 The film is taken from a novel, "Contraband", by Charles Buddington Kelland.

 The last film directed by Alan Crosland the cooperation with distributor Paramount Pictures.
</item 1>

<item 2>
Benjamin A. Rogge
Benjamin A. Rogge (June 18, 1920 – November 17, 1980) was an American economist, college administrator, and libertarian writer, speaker and foundation advisor.

 Rogge received an A.B. degree from Hastings College and an M.A. from the University of Nebraska Lincoln.

 Rogge received his PhD in economics from Northwestern.

 At Wabash College, Rogge taught in the summer Institute for Professional Development, in addition to his usual teaching in economics.

 Rogge co-authored an economics principles textbook with John Van Sickle.

 One strength of the text is the account that it gives of Joseph Schumpeter's process of creative destruction.

 Rogge helped organize a series of lectures by Milton Friedman at Wabash that were eventually developed into Friedman's "Capitalism and Freedom" book.

 Much later, Rogge participated in a brainstorming session for Friedman's Free to Choose television series.

 Liberty Fund was founded with money from Pierre Goodrich, who sought advice from Rogge during the Fund's early years.

 Rogge served for many years as a Liberty Fund trustee.
</item 2>

<item 3>
Richard W. Aldrich
Richard Warren Aldrich is an American neuroscientist who is currently the Karl Folkers Chair of Interdisciplinary Medical Research and Professor of Neurobiology
in the School of Biological Sciences at the University of Texas.

 Graduating from the University of Arizona with a BS in Biological Sciences (1975), Aldrich went on to earn a Ph. D. in Neuroscience from Stanford University
(1980).

 After completing a post-doctoral fellowship in physiology at Yale University under the direction of W. Knox Chandler and Charles F. Stevens, Aldrich was hired
to teach at Yale, instructing in the Department of Molecular Neurobiology.

 In 1985, Aldrich returned to Stanford to teach neurobiology and physiology, eventually serving as Chair of the Department of Molecular and Cellular Physiology
from 2001 to 2004.

 He was an Investigator in the Howard Hughes Medical Institute from 1990 until 2006.

 Aldrich's research has focused on the "molecular mechanisms of ion channel function and their role in electrical signaling."

 Aldrich has served as the President of the Society of General Physiologists and the Biophysical Society.
</item 3>

<item 4>
Lady Tubbs
Lady Tubbs is a 1935 American comedy film directed by Alan Crosland and written by Barry Trivers.

 The film stars Alice Brady, Douglass Montgomery, Anita Louise, Alan Mowbray, June Clayworth and Hedda Hopper.

 The film was released on July 2, 1935, by Universal Pictures.
</item 4>

<item 5>
Blitz Kids
The Blitz Kids were a group of young people who frequented the weekly Blitz club-night in Covent Garden, London in 1979-80, and are credited with launching the
New Romantic subcultural movement.

 It was Andrew Czezowski (Ex manager of The Damned) and Susan Carrington who went on to start The Roxy club with Barry Jones that introduced Steve Strange and
Rusty Egan to the Blitz in Covent Garden, which started the New Romantic Movement.

 Among the many attendees were Rusty Egan, Steve Strange, Boy George, Marilyn, Alice Temple, Perri Lister, Princess Julia, Philip Sallon, Carl Teper and Martin
Degville (later to be the frontman of Tony James' Sigue Sigue Sputnik).

 Crucially, the club lay between two art colleges (St Martin's School and Central School) and became a testbed for student fashion designers who set London
ablaze during the 1980s.
</item 5>

<item 6>
Steve Alvord
Steven Lee Alvord (born October 2, 1964 in Bellingham, Washington) is a former professional American football defensive tackle and defensive end in the National
Football League and World League of American Football.

 In his four-year pro career he played for the St. Louis/Phoenix Cardinals of the NFL, and the Barcelona Dragons of the WLAF.

 Alvord played college football at Washington.

He has a cool daughter, happy birthday Katie.
</item 6>

<item 7>
Kurt Voss
Kurt Voss (born Kurt Christopher Peter Wössner) is an American film director, screenwriter and musician-songwriter.

 Voss's credits include Will Smith's debut "Where The Day Takes You"; the Justin Theroux, Alyssa Milano and Ice T action film "Below Utopia"; actress Jaime
Pressly's debut feature "", and rock and roll related films including "Down and Out with the Dolls" and "Ghost on The Highway: A Portrait of Jeffrey Lee Pierce
and The Gun Club".
</item 7>

<item 8>
Luther Campbell
Luther Roderick Campbell (born December 22, 1960), also known as Luke Skyywalker and simply Luke, is an American record label owner, rap performer, promoter,
and actor.

 He is best known as a one-time member and leader of rap group 2 Live Crew, and star of his own short-lived show on VH1, "Luke's Parental Advisory".

 As a result of one of the group's songs, which used a parody of Roy Orbison's "Oh, Pretty Woman", Campbell was party to "Campbell v. Acuff-Rose Music, Inc.",
which was argued in front of the U.S. Supreme Court.
</item 8>

<item 9>
Al Ulmer
Alfred C. Ulmer, Jr. was born in Jacksonville, Florida in August 1916.

 He was of Swiss extraction on his father's side, his father having been born in Zurich.

 Ulmer graduated from Princeton University in 1939 and joined the United States Navy prior to the start of World War II, ultimately becoming a major head of
intelligence operations during World War II.

 He married Doris Gibson Bridges and had three sons (Alfred III, James and Nicolas) and a daughter (Marguerite).

 He received the Intelligence Medal of Merit when he retired from his position in 1962.

 Ulmer then went on to business and in the 1980s joined the Swiss banking firm Lombard Odier et Cie. in Geneva, later setting up Lombard Odier's operations in
Bermuda.

 He died on June 22, 2000 in Virginia Beach, Virginia.
</item 9>

<item 10>
Adam Fox
Adam Fox (1883 – 1977), Canon, was the Dean of Divinity at Magdalen College, Oxford.

 He was one of the first members of the "Inklings", a literary group which also included C.S. Lewis and J.R.R. Tolkien.

 Between 1938 and 1942 he was Professor of Poetry.

 Later he became Canon of Westminster Abbey and he is buried there in Poet's Corner.

 He was also Warden (Headmaster) of the famous Radley College.
</item 10>

<item 11>
Alan Young
Alan Young (born Angus Young; November 19, 1919 – May 19, 2016) was a British-born Canadian-American actor, voice actor, comedian and radio and television
host/personality who "TV Guide" called "The Charlie Chaplin of Television".

 He was best known for his role as naive Wilbur Post in the television comedy series "Mister Ed" (1961–1966).

 Young was also the voice of Disney's Scrooge McDuck for over thirty years, first in the Academy Award-nominated short film "Mickey's Christmas Carol" (1983)
and in various other films, TV series and video games until his death.

 During the 1940s and 1950s, he starred in his own variety/comedy sketch shows "The Alan Young Show" on radio and television, the latter gaining him two Emmy
Awards in 1951.

 He also appeared in a number of feature films, starting from 1946, including the 1960 film "The Time Machine" and from the 1980s gaining a new generation of
viewers appearing in numerous Walt Disney Productions films as both an actor and voice actor.
</item 11>

<item 12>
Araby Lockhart
Araby Lockhart (born December 4, 1926) is a Canadian stage and television actress, best known for her performances in the films "Capote" and "Police Academy"
and her stage performances as a member of Hart House Theatre and the Straw Hat Players.

 Lockhart has also served as President of the Actors' Fund of Canada.
</item 12>

<item 13>
Midnight Alibi
Midnight Alibi is a 1934 sound film directed by Alan Crosland, produced by First National Pictures, distributed by [[Warner Bros].]

 and starring [[Richard Barthelmess]].

 Midnight Alibi is an adaptation of [[Damon Runyon]]'s 1933 short story "The Old Doll's House".
</item 13>

<item 14>
Allen Klein
Allen Klein (December 18, 1931 July 4, 2009) was an American businessman, music publisher, writers' representative, filmmaker and record label executive, most
noted for his tough persona and aggressive, innovative negotiation tactics, many of which established higher industry standards for compensating recording
artists.

 He founded ABKCO Music & Records Incorporated.

 Klein revolutionized the income potential of recording artists, who previously had been routinely victimized by onerous record company contracts.

 He first scored massive monetary and contractual windfalls for Buddy Knox and Jimmy Bowen, one-hit rockabillies of the late 1950s, then parlayed his early
successes into a position managing Sam Cooke, and eventually managed the Beatles and the Rolling Stones simultaneously, along with many other artists, becoming
one of the most powerful individuals in the music industry during his era.
</item 14>

<item 15>
Oswalt Kolle
Oswalt Kolle (2 October 1928, Kiel – 24 September 2010, Amsterdam) was a German sex educator, who became famous during the late 1960s and early 1970s for his
numerous pioneering books and films on human sexuality.

 His work was translated into all major languages, while his films found an audience of 140 million worldwide.

 In his 1997 book "Open to Both Sides" he came out as bisexual.

 He was awarded the Magnus Hirschfeld Medal in 2000.
</item 15>

<item 16>
Walter Cunningham
Ronnie Walter Cunningham (born March 16, 1932), (Col, USMCR, Ret.)

, better known as Walter Cunningham, is a retired American astronaut.

 In 1968, he was a Lunar Module Pilot on the Apollo 7 mission.

 He was NASA's third civilian astronaut (after Neil Armstrong and Elliot See), and has also been a fighter pilot, physicist, entrepreneur, venture capitalist,
author of "The All-American Boys", lecturer, and host of the radio show "Lift-off to Logic".

 Walter Cunningham attended UCLA.
</item 16>

<item 17>
Kevin Brownlow
Kevin Brownlow (born 2 June 1938) is a British film historian, television documentary-maker, filmmaker, author, and film editor.

 Brownlow is best known for his work documenting the history of the silent era.

 Brownlow became interested in silent film at the age of eleven.

 This interest grew into a career spent documenting and restoring film.

 He has rescued many silent films and their history.

 His initiative in interviewing many largely forgotten, elderly film pioneers in the 1960s and 1970s preserved a legacy of early mass-entertainment cinema.

 Brownlow received an Academy Honorary Award at the 2nd Annual Governors Awards given by the Academy of Motion Picture Arts and Sciences on 13 November 2010.

 This was the first occasion on which an Academy Honorary Award was given to a film preservationist.
</item 17>

<item 18>
The Personality Kid
The Personality Kid is a 1934 American drama film directed by Alan Crosland, starring Pat O'Brien and Glenda Farrell.

 The film was based on a story by Gene Towne and C. Graham Baker.

 It was released by Warner Bros. in July 7, 1934.

 A young prizefighter's success corrupts him and leads him to neglect his wife.
</item 18>

<item 19>
Alan Crosland
Alan Crosland (August 10, 1894 – July 16, 1936) was an American stage actor and film director.
</item 19>

<item 20>
General Crack
General Crack is a 1930 American Pre-Code part-talkie historical costume melodrama with Technicolor sequences which was directed by Alan Crosland and produced
and distributed by Warner Bros. It was filmed and premiered in 1929, and released early in 1930.

 It stars John Barrymore in his first full-length all-talking feature.

 The film would prove to be Crosland and Barrymore's last historical epic together.
</item 20>
=== END ITEM id=12cb9a0d239a0cc4 ===

=== ITEM id=9f067031eb71b91a ===
Gold sentences and facts:
Sentence 0:  The event was broadcast live on BBC One and was hosted by Graham Norton.
  Fact 0.0: The event was broadcast live on BBC One.
  Fact 0.1: Graham Norton hosted the event.
Sentence 1: Graham William Walker (born 4 April 1963), better known as Graham Norton, is an Irish television and radio presenter, DJ, comedian, actor, and writer.
  Fact 1.0: Graham William Walker was born on 4 April 1963.
  Fact 1.1: Graham William Walker is better known as Graham Norton.
  Fact 1.2: Graham Norton is an Irish television presenter.
  Fact 1.3: Graham Norton is an Irish radio presenter.
  Fact 1.4: Graham Norton is an Irish DJ.
  Fact 1.5: Graham Norton is an Irish comedian.
  Fact 1.6: Graham Norton is an Irish actor.
  Fact 1.7: Graham Norton is an Irish writer.

Retrieved items:
<item 1>
The text surveys awards and broadcasters: the Soap Opera Digest Hottest Male Star award ran from 1993–1999. BAFTA Television Awards began in 1955; Best Actress
became performance-based in 1969, nominees were listed from 1970, and the category split in 2010. It notes ceremony details for 1997–2009 and 2012, plus the
separate Children’s Awards (since 1996) and BAFTA Scotland (formed 1986
</item 1>

<item 2>
Password (UK game show)
Password was a British panel game show based on the US version of the same name.

 It was originally aired on ITV produced by ATV from 12 March to 10 September 1963 hosted by Shaw Taylor, then it aired on BBC2 from 24 March to 28 April 1973
hosted by Brian Redhead before moving to its flagship channel BBC1 from 7 January 1974 to 1976 first hosted by Eleanor Summerfield then by Esther Rantzen, it
was then aired on Channel 4 produced by Thames in association with Talbot Television and Goodson-Todman Productions from 6 November 1982 to 14 May 1983 hosted
by Tom O'Connor and then finally aired back on ITV produced by Ulster from 22 July 1987 to 5 August 1988 hosted by Gordon Burns.
</item 2>

<item 3>
Graham Norton
Graham William Walker (born 4 April 1963), better known as Graham Norton, is an Irish television and radio presenter, DJ, comedian, actor, and writer.

 He is a five-time BAFTA TV Award winner for his comedy chat show "The Graham Norton Show".

 Previously shown on BBC Two, it took the prestigious Friday night slot on BBC One from "The Jonathan Ross Show" in 2010.
</item 3>

<item 4>
British Academy Television Awards 2009
The 2009 British Academy Television Awards were held on 26 April at the Royal Festival Hall in London.

 The event was broadcast live on BBC One and was hosted by Graham Norton.

 The nominations were announced on 24 March.

 Winners in bold.
</item 4>

<item 5>
Academy Award for Best Film Editing
This process is essentially the reverse of that of the British Academy of Film and Television Arts (BAFTA); nominations for the BAFTA Award for Best Editing are
done by a general ballot of Academy voters, and the winner is selected by members of the editing chapter.
</item 5>

<item 6>
The MTV Best New Artist award began in 1984 as Best New Artist in a Video; renamed in 2007, it briefly honored an artist’s yearly work, then returned to
video-based awards and became Artist to Watch (2013–15). Actor-comedian Shaheed Woods is from Jersey City. BBC Somali leadership shifted among non-Somali
managers. Tanzanian actress Elizabeth Michael won major regional awards. The AMVCAs recognize film and TV; launched in 2013, they are
</item 6>

<item 7>
Cate Blanchett (born 14 May 1969) is an acclaimed Australian actress and theatre director who has won two Academy Awards, three Golden Globes, three BAFTAs, six
AACTA Awards and three Screen Actors Guild Awards. She rose to international prominence as Elizabeth I in *Elizabeth* (1998), won a supporting-actress Oscar for
portraying Katharine Hepburn in *The Aviator* (2004), and earned a best-actress Oscar for *Blue
</item 7>

<item 8>
18 Doughty Street
18 Doughty Street was a British political Internet-based broadcaster that hosted a webcast as its chief product.

 It began broadcasting at 18:55 on 10 October 2006, from its studio at 18 Doughty Street in the Bloomsbury area of London, and ceased broadcasting at 23:00 on
Thursday 8 November 2007.

 It claimed to be Britain's first Internet-based TV station.
</item 8>

<item 9>
2013 Africa Magic Viewers Choice Awards
The 2013 Africa Magic Viewers Choice Awards were held on 9 March 2014 and co-hosted by Big Brother Africa presenter IK Osakioduwa and StarGist’s host, Vimbai
Mutinhiri.

 Ivie Okujaiye and Olu Jacobs were honored with the TrailBlazer and Industry Merit Awards respectively.
</item 9>

<item 10>
British Academy Television Award for Best Actress
This is a list of the British Academy Television Awards for Best Actress.

 The British Academy Television Awards began in 1955.

 The Best Actress award was initially given as an 'individual honour' without credit to a particular performance until 1969 when Wendy Craig won for her
performance in "Not in Front of the Children".

 Since 1970, nominees have been announced in addition to the winner and are listed with the winner highlighted in blue.

 The Actress category was split into Leading Actress and Supporting Actress starting in 2010.
</item 10>

<item 11>
BAFTA Scotland
BAFTA in Scotland is the Scottish branch of the British Academy of Film and Television Arts.

 Formed in 1986, the branch holds two annual awards ceremonies recognising the achievement by performers and production staff in Scottish film, television and
video games.

 These Awards are separate from the British Academy Television Awards and British Academy Film Awards.
</item 11>

<item 12>
British Academy Children's Awards
The British Academy Children's Awards are presented in an annual award show hosted by the British Academy of Film and Television Arts (BAFTA).

 They have been awarded annually since 1996.

 Before that, children's awards were a part of the main British Academy Television Awards.
</item 12>

<item 13>
British Academy Television Awards 1997
The 1997 British Academy Television Awards were held on 29 April at the Royal Albert Hall in London, as a joint ceremony with the British Academy Film Awards.

 To date, it is the last occasion upon which the two sets awards have been given jointly at the same event; from 1998, the Film and Television Awards were given
at separate ceremonies, for the first time since 1968.
</item 13>

<item 14>
Adele
Adele Laurie Blue Adkins (born 5 May 1988) ( ) is an English singer-songwriter.

 After graduating from the BRIT School for Performing Arts and Technology in 2006, Adele was given a recording contract by XL Recordings after a friend posted
her demo on Myspace the same year.

 In 2007, she received the Brit Awards "Critics' Choice" award and won the BBC Sound of 2008 poll.

 Her debut album, "19", was released in 2008 to commercial and critical success.

 It is certified seven times platinum in the UK, and three times platinum in the US.

 The album contains her first song, "Hometown Glory", written when she was 16, which is based on her home suburb of West Norwood in London.

 An appearance she made on "Saturday Night Live" in late 2008 boosted her career in the US.

 At the 51st Grammy Awards in 2009, Adele received the awards for Best New Artist and Best Female Pop Vocal Performance.
</item 14>

<item 15>
Danny Boyle
Danny Boyle (born 20 October 1956) is an English director, producer, screenwriter and theatre director, known for his work on films including "Shallow Grave",
"Trainspotting", "The Beach", "28 Days Later", "Sunshine", "Slumdog Millionaire", "127 Hours", and "Steve Jobs".

 His debut film "Shallow Grave" won the BAFTA Award for Best British Film.

 Boyle's 2008 film "Slumdog Millionaire" was nominated for ten Academy Awards and won eight, including the Academy Award for Best Director.

 He also won the Golden Globe and BAFTA Award for Best Director.

 Boyle was presented with the Extraordinary Contribution to Filmmaking Award at the 2008 Austin Film Festival, where he also introduced that year's AFF Audience
Award Winner "Slumdog Millionaire".
</item 15>

<item 16>
British Academy Television Awards
The British Academy Television Awards, also known as the BAFTA Television Awards, are presented in an annual award show hosted by the British Academy of Film
and Television Arts (BAFTA).

 They have been awarded annually since 1955.

 It is the British equivalent to the Emmy Awards in the United States and Logie Awards in Australia.
</item 16>

<item 17>
British Academy Television Awards 1998
The 1998 British Academy Television Awards were held on 18 May at the Prince of Wales Theatre in London.

 The ceremony was broadcast on ITV, hosted by Bob Monkhouse, and it was the first occasion since 1968 that the Television Awards had been held separately from
the British Academy Film Awards, instead of as a joint ceremony.
</item 17>

<item 18>
Geoffrey Rush
Geoffrey Roy Rush {'1': ", '2': ", '3': ", '4': "} (born 6 July 1951) is an Australian actor and film producer.

 Rush is the youngest amongst the few people who have won the "Triple Crown of Acting": the Academy Award, the Primetime Emmy Award, and the Tony Award.

 He has won one Academy Award for acting (from four nominations), three British Academy Film Awards (from five nominations), two Golden Globe Awards and four
Screen Actors Guild Awards. Rush is the founding President of the Australian Academy of Cinema and Television Arts and was named the 2012 Australian of the
Year.

 He is also the first actor to win the Academy Award, BAFTA Award, Critics' Choice Movie Award, Golden Globe Award, and Screen Actors Guild Award for a single
performance in film for his performance in "Shine" (1996).
</item 18>

<item 19>
2012 British Academy Television Awards
The 2012 British Academy Television Awards (formally known as the Arqiva British Academy Television Awards) were held on 27 May 2012 at the Royal Festival Hall
in London.
</item 19>

<item 20>
British Fantasy Award
The British Fantasy Awards are administered annually by the British Fantasy Society (BFS) and were first awarded in 1976.

 Prior to that they were known as The August Derleth Fantasy Awards (see August Derleth Award).

 First awarded in 1972 (The Knight of Swords by Michael Moorcock) only for novels, the number of award categories increased and in 1976 the BFS renamed them
collectively the British Fantasy Awards.

 The current award categories are Best Fantasy Novel (the Robert Holdstock Award), Best Horror Novel (the August Derleth Award), Best Novella, Best Short Story,
Best Independent Press, Best Artist, Best Anthology, Best Collection, Best Comic/Graphic Novel, Best Non-Fiction, and Best Newcomer (the Sydney J. Bounds
Award), while the Karl Edward Wagner Award for "important contribution to the genre or the Society" is given at the discretion of the BFS committee.

 The membership of the BFS vote to determine the shortlists of the awards, the winners being decided by juries.
</item 20>
=== END ITEM id=9f067031eb71b91a ===

=== ITEM id=122d81071ded93ec ===
Gold sentences and facts:
Sentence 0: In 1980 , The Shining became the basis for a film adaptation directed by Stanley Kubrick . Kubrick 's vision for the movie differed from King 's significantly in many ways , including the portrayal of the Overlook Hotel . The exteriors of Kubrick 's Overlook were supplied by the Timberline Lodge on the slopes of Mt . Hood in Oregon . Inspiration for the interior sets ( erected at Elstree Studios in England ) came from the 1927 Ahwahnee Hotel in Yosemite National Park . The management of the Timberline Lodge , fearful that guests would refuse to stay in their Room 217 if it were featured in a horror movie , insisted that Kubrick change the haunted room in the film to Room 237 .
  Fact 0.0: The Shining became the basis for a film adaptation in 1980.
  Fact 0.1: The Shining film adaptation was directed by Stanley Kubrick.
  Fact 0.2: Kubrick's vision for the movie differed from Stephen King's significantly in many ways.
  Fact 0.3: Kubrick's vision differed from King's in the portrayal of the Overlook Hotel.
  Fact 0.4: The exteriors of Kubrick's Overlook were supplied by the Timberline Lodge.
  Fact 0.5: The Timberline Lodge is on the slopes of Mt. Hood in Oregon.
  Fact 0.6: Inspiration for the interior sets of the Kubrick film came from the 1927 Ahwahnee Hotel in Yosemite National Park.
  Fact 0.7: The interior sets were erected at Elstree Studios in England.
  Fact 0.8: The management of the Timberline Lodge was fearful that guests would refuse to stay in their Room 217 if it were featured in a horror movie.
  Fact 0.9: The management of the Timberline Lodge insisted that Kubrick change the haunted room in the film to Room 237.

Retrieved items:
<item 1>
The Stanley Hotel
Famous guests ( edit ) The Stanley Hotel has hosted the following persons of note : 1934 - Erich Fromm , the German psychoanalyst 1936 - Gov. Alf Landon ( R ,
Kansas ) : opponent to Franklin Delano Roosevelt 's re-election 1974 - Stephen King , author who was inspired to write The Shining from his stay in room 217
1976 - Bob Dylan & Joan Baez , classic rock icons during the Rolling Thunder Revue tour 1994 - HM Emperor Akihito of Japan with consort and crown prince , on a
state visit to the US Ownership History ( edit ) 1908 - 26 - Freelan Oscar Stanley 1926 - 29 - The Stanley Corporation 1929 - 30 - Freelan Oscar Stanley 1930 -
?
</item 1>

<item 2>
The Stanley Hotel
The hotel was not equipped with heat until 1983 and closed for the winter every year . The presence of the hotel and Stanley 's own involvement greatly
contributed to the growth of Estes Park ( incorporated in 1917 ) and the creation of the Rocky Mountain National Park ( established in 1915 ) . Stanley operated
the hotel almost as a pastime remarking once that he spent more money than he made each summer . In 1926 , he sold the Stanley to a private company incorporated
for the sole purpose of running it . The venture failed and , in 1929 , Stanley purchased his property out of foreclosure selling it again , in 1930 , to fellow
auto and hotel magnate Roe Emery of Denver . During Emery 's tenure as owner , the structures were painted white inside and out and most of the original electro
- gas fixtures were replaced . Gallery ( edit ) June 2008 February 2011 South elevation Lobby looking east Music Room looking south Architecture ( edit ) The
Stanley Hotel National Register Historic District contains eleven contributing buildings including the main hotel , a concert hall , carriage house and The
Lodge , a smaller bed - and - breakfast originally called Stanley Manor .
</item 2>

<item 3>
The Stanley Hotel
album.rmnp100.com . Retrieved 14 October 2017 . External links ( edit ) Official Website Stanley Hotel National Register Nomination Rocky Mountain National Park
Attractions Alpine Visitor Center Alpine Tundra Research Beaver Meadows Visitor Center Agnes Vaille Shelter Dutchtown ( ghost town ) Fall River Pass Horseshoe
Park Kawuneeche Valley Lulu City ( ghost town ) Lumpy Ridge Middle Park Milner Pass ( Continental Divide ) Moraine Park Museum and Amphitheater Petit Grepon (
spire ) Upper Beaver Meadows Wild Basin Peaks Chief Cheley Peak Fairchild Mountain Hagues Peak Hallett Peak Longs Peak Mount Chiquita Mount Ida Mount Julian
Mount Alice Mount Meeker Mummy Mountain Mummy Range Never Summer Mountains Flattop Mountain Lean Mountain Mount Richthofen Static Peak Taylor Peak Twin Sisters
Peaks Ypsilon Mountain Hiking trails and technical climbs Hiking trails Bear Lake Bierstadt Lake Continental Divide Trail East Inlet Trail East Longs Peak Trail
-- Longs Peak Trail -- Keyhole Route -- Shelf Trail Fern Lake Trail Flattop Mountain Trail Lake Haiyaha Trail Lost Lake Trail Shadow Mountain Trail Thunder Lake
Trail - Bluebird Lake Trail Upper Beaver Meadows Technical climbs Casual Route Northcutt - Carter
</item 3>

<item 4>
The Stanley Hotel
Unpopular with the local ranchers and farmers , Dunraven left the area for the last time in 1884 relegating the ranch to the management of an overseer .
Dunraven 's presence in Colorado had become so well known in the United States that his situation was parodied in Charles King 's novel Dunraven Ranch ( 1892 )
as well as James A. Michener 's Centennial ( 1974 ) . His reputation was such that , when Stanley suggested `` The Dunraven '' as a name for his new hotel , 180
people signed a buckskin petition requesting that he name it for himself instead . The structure was completed in 1909 and featured a hydraulic elevator , dual
electric and gas lighting , running water , a telephone in every guest room and a fleet of specially - designed Stanley `` Model Z '' Mountain Wagons to bring
guests from the train depot twenty miles away ; all of this at a time when Estes Park was little more than a locale for hunters and naturalists . Originally ,
Stanley chose an ocher color for the hotel 's exterior with white accents and trim .
</item 4>

<item 5>
The Deer Hunter
His direction to his actors : `` You put the gun to your head , Chris , you shoot , you fall over and Bobby cradles your head . '' Filming locations ( edit )
Lemko Hall St. Theodosius Russian Orthodox Cathedral , in the Tremont neighborhood of Cleveland , Ohio . The name plaque is clearly visible in one scene . Lemko
Hall , Cleveland , Ohio . Also located in Tremont , the wedding banquet was filmed here . The name is clearly visible in one scene . U.S. Steel Central Furnaces
in Cleveland , Ohio . Opening sequence steel mill scenes . Patpong , Bangkok , Thailand , the area used to represent Saigon 's red light district . Sai Yok ,
Kanchanaburi Province , Thailand Mount Baker - Snoqualmie National Forest and Nooksack Falls in the North Cascades range of , Washington , deer hunting scenes .
Steubenville , Ohio , for some mill and neighborhood shots . Struthers , Ohio , for external house and long - range road shots .
</item 5>

<item 6>
The Stanley Hotel
The Stanley Hotel U.S. National Register of Historic Places U.S. Historic district Location 333 Wonderview Avenue , Estes Park , Colorado Coordinates 40 ° 23 ′
0 '' N 105 ° 31 ′ 6 '' W ﻿ / ﻿ 40.38333 ° N 105.51833 ° W ﻿ / 40.38333 ; - 105.51833 Coordinates : 40 ° 23 ′ 0 '' N 105 ° 31 ′ 6 '' W ﻿ / ﻿ 40.38333 ° N
105.51833 ° W ﻿ / 40.38333 ; - 105.51833 Architect Freelan Oscar Stanley , T. Robert Weiger , Henry Rogers Architectural style Colonial Revival NRHP reference #
85001256 Added to NRHP May 26 , 1977 ( Expanded June 20 , 1985 & April 16 , 1998 ) The Stanley Hotel is a 142 - room Colonial Revival hotel in Estes Park ,
Colorado .
</item 6>

<item 7>
The Stanley Hotel
That night , according to King , `` I dreamed of my three - year - old son running through the corridors , looking back over his shoulder , eyes wide ,
screaming . He was being chased by a fire - hose . I woke up with a tremendous jerk , sweating all over , within an inch of falling out of bed . I got up , lit
a cigarette , sat in a chair looking out the window at the Rockies , and by the time the cigarette was done , I had the bones of The Shining firmly set in my
mind . '' The Shining was published in 1977 and became the third great success of King 's career after Carrie and ' Salem 's Lot . The Overlook Hotel - the
fictional hotel in King 's book inspired by the Stanley - is an evil entity haunted by its many victims . Room 217 of the Overlook features prominently in the
novel , having been the room where King spent the night at the Stanley . This is the room on the second floor in the center of the west wing with a balcony
overlooking the south terrace . Room 217 remains the hotel 's most requested accommodation .
</item 7>

<item 8>
The Stanley Hotel
Stanley holding one of his violins . The sculpture was installed and dedicated on September 29 , 2016 . They used another hotel to film the outside shots and
the Stanley for inside shots . The Shining ( edit ) Cover of The Shining , first edition , 1977 On October 30 , 1974 , horror writer Stephen King and his wife
Tabitha spent one night at the Stanley Hotel during their one year of residency in Boulder , Colorado . They were driving through Estes Park as night approached
when they happened upon the Stanley Hotel . They decided to book a room and , upon checking in , discovered that they were the only overnight guests . `` They
were just getting ready to close for the season , and we found ourselves the only guests in the place -- with all those long , empty corridors . '' He and his
wife were served dinner in an empty dining room accompanied by canned orchestral music . `` Except for our table all the chairs were up on the tables . So the
music is echoing down the hall , and , I mean , it was like God had put me there to hear that and see those things . ''
</item 8>

<item 9>
The Stanley Hotel
The hedge maze ( edit ) In 2015 , the open area in front of the hotel , originally a driveway for Stanley Steamers and a promenade for guests to enjoy mountain
views , was replaced with a hedge maze . This non-historic feature was added to evoke the hotel 's connection to The Shining . Although a hedge maze features
prominently in Stanley Kubrick 's version of The Shining , no such feature can be found in Stephen King 's novel . The lawn of the Overlook Hotel , as King
imagined it , was adorned with topiary animals and it was set that way for the shooting of the miniseries in 1996 . Historically , neither feature existed at
the Stanley . The design was the result of a competition , chosen from amongst 300 entrants from across the globe . The winning submission was designed by New
York architect Mairim Dallaryan Standing . In 2016 , John Cullen , owner of the Stanley Hotel , announced a competition for a sculpture to be the centerpiece of
the terrace in front of the hotel . Sculptors Sutton Betti and Daniel Glanz won the competition with a sculpture of F.O.
</item 9>

<item 10>
The Stanley Hotel
New York Times . Retrieved 17 September 2015 . ^ Jump up to : Beahm , George ( September 1998 ) . Stephen King from A to Z : An Encyclopedia of His Life and
Work . Andrews McMeel Publishing . ISBN 9780836269147 . Jump up ^ `` The Stephen King Companion '' Beahm , George Andrews McMeel press 1989 Jump up ^ `` Stephen
King Country '' Beahm , George Running Press 1999 Jump up ^ Vvdailypress.com Archived October 18 , 2006 , at the Wayback Machine . Jump up ^ `` Stephen King :
America 's Best Loved Boogeyman '' Beahm , George Andrews McMeel Press 1998 Jump up ^ `` Stanley Hotel Ghost Story '' . Allstays.com . Retrieved 2007 - 05 - 09
. Jump up ^ McHargue , Brad . `` Inaugural Stanley Film Festival to Showcase Independent Horror Cinema May 2 -- 5 at the Stanley Hotel '' . Mile High Cinema .
Retrieved 19 February 2013 .
</item 10>

<item 11>
The Stanley Hotel
Contents ( hide ) 1 History 2 Gallery 3 Architecture 3.1 Main Building 3.2 Concert Hall 3.3 The Lodge 3.4 The Hedge Maze 4 The Shining 5 Film location and arts
venue 6 Haunted reputation 7 Famous Guests 8 Ownership History 9 See also 10 References 11 External links History ( edit ) In 1903 , the Yankee steam - powered
car inventor Freelan Oscar Stanley ( 1849 - 1940 ) was stricken with a life - threatening resurgence of tuberculosis . The most highly recommended treatment of
the day was fresh , dry air with lots of sunlight and a hearty diet . Therefore , like many `` lungers '' of his day , Stanley resolved to take the curative air
of Rocky Mountain Colorado . He and Flora arrived in Denver in March and , in June , decided to spend the rest of the summer in the mountains , in Estes Park .
Over the course of the season , Stanley 's health improved dramatically . Impressed by the beauty of the valley and grateful for his recovery , he decided to
return every year .
</item 11>

<item 12>
The Stanley Hotel
The stage features a trap door , used for theatrical entrances and exits . The lower level once housed a bowling alley . This feature has long since disappeared
but it possibly resembled the one at the Stanley 's Hunnewell Club in Newton , pictures of which are archived in the Newton Free Library . The hall underwent
extensive repair and renovation in the 2000s . The Lodge ( edit ) Once called Stanley Manor , this smaller hotel between the main structure and the concert hall
is a 2 : 3 scaled - down version of the main hotel . Unlike its model , the manor was fully heated from completion in 1910 which may indicate that Stanley
planned to use it as a winter resort when the main building was closed for the season . However , unlike many other Colorado mountain towns now famous for their
winter sports , Estes Park never attracted off - season visitors in Stanley 's day and the manor remained empty for much of the year . Today it is called The
Lodge and serves as a bed - and - breakfast off - limits to the public .
</item 12>

<item 13>
The Stanley Hotel
Approximately five miles from the entrance to Rocky Mountain National Park , the Stanley offers panoramic views of Lake Estes , the Rockies and especially Long
's Peak . It was built by Freelan Oscar Stanley of Stanley Steamer fame and opened on July 4 , 1909 , catering to the American upper class at the turn of the
century . The hotel and its surrounding structures are listed on the National Register of Historic Places . The Stanley Hotel hosted the horror novelist Stephen
King , serving as inspiration for the Overlook Hotel in his 1977 bestseller The Shining and its 1980 film adaption of the same name , as well as the location
for the 1997 miniseries . Today , it includes a restaurant , spa , and bed - and - breakfast and provides guided tours which feature the history and alleged
paranormal activity of the site .
</item 13>

<item 14>
The Stanley Hotel
- Roe Emery Maurice L. Albertson , Civil Engineer at CSU Maxwell Abbell , Chicago real estate investor 1995 -- present - Grand Heritage Hotel Group See also (
edit ) Freelan Oscar Stanley The Shining ( novel ) The Shining ( film ) The Shining ( miniseries ) Colonial Revival Architecture Estes Park , CO National
Register of Historic Places listings in Larimer County , Colorado References ( edit ) ^ Jump up to : National Park Service ( 2008 - 04 - 15 ) . `` National
Register Information System '' . National Register of Historic Places . National Park Service . ^ Jump up to : `` Rocky Mountain Legends '' .
LegendsOfAmerica.com . Missing or empty url = ( help ) ; access - date = requires url = ( help ) ^ Jump up to : `` Rocky Mountain National Park - Culture '' .
US-Parks.com . Retrieved 2007 - 05 - 10 . Jump up ^ Turkewitz , Julie ( 3 September 2015 ) . `` Hotel That Inspired ' The Shining ' Builds on Its Eerie Appeal
'' . New York Times . Retrieved 17 September 2015 .
</item 14>

<item 15>
The Stanley Hotel
Mile High Cinema . Retrieved 19 February 2013 . Jump up ^ Walker , Chris ( 15 November 2016 ) . `` Stanley Hotel Cancels 2017 Horror Film Fest ; Film Center
Director Resigns '' . Westword . Retrieved 27 March 2017 . Jump up ^ `` Haunted Hotel History '' . www.stanleyhotel.com . Jump up ^ `` Stanley Ghost Stories
Shine with Authenticity '' . www.stanleyhotel.com . Jump up ^ McCarthy , Sky ( 14 April 2016 ) . `` Stanley Hotel guest captures creepy figure in lobby '' . Fox
News . Jump up ^ `` Hotel Tours Estes Park Colorado Tours The Stanley Hotel '' . www.stanleyhotel.com . Jump up ^ `` UPDATED : Haunted Stanley Hotel Suspends
Ghost Hunts '' . Jump up ^ `` The Stanley Hotel : Season 2 , Episode 22 '' . Syfy . Jump up ^ `` Best of the Stanley Hotel : Season 3 , Episode 5 '' . Syfy .
Jump up ^ `` Stanley Hotel - Ghost Adventures - TravelChannel.com '' . Travel Channel .
</item 15>

<item 16>
The Stanley Hotel
The Hotel has also been used as a filming location for other movies and TV shows ; most notably , as the fictional `` Hotel Danbury '' of Aspen , CO , in the
1994 film Dumb and Dumber . From 2013 to 2015 , the hotel property hosted the Stanley Film Festival , an independent horror film festival operated by the Denver
Film Society , held in early May . The festival featured screenings , panels , student competitions , audience awards and receptions . The Stanley Film Festival
was put on hiatus in 2016 , and canceled for 2017 . The historic Stanley Concert Hall serves as venue for various musical groups such as country - punk band
Murder By Death which has performed a Shining - themed series of concerts in the space . Haunted reputation ( edit ) Despite a peaceful early history , in the
years following the publication of The Shining , The Stanley Hotel has gained a reputation among paranormal investigators for frequent activity . The hotel
offers guided `` Ghost Tours '' to guests and visitors which feature spaces reputed to be exceptionally active . The hotel has also served as a location for
numerous paranormal investigation shows such as Ghost Hunters and Ghost Adventures .
</item 16>

<item 17>
The Stanley Hotel
Main building ( edit ) The floor plan of the main hotel building was laid out to accommodate the various activities popular with the American upper class at the
turn of the twentieth century and the spaces are decorated accordingly . The music room , for instance , with its cream - colored walls ( originally green and
white ) , large windows and fine , classical plaster - work was designed for letter - writing during the day and chamber music at night - cultured pursuits
perceived as feminine . On the other hand , the smoking lounge ( today the Piñon Room ) and adjoining billiard room , with their dark stained - wood elements
and granite fireplace were designated for enjoyment by male guests . Stanley himself , having been raised in a Protestant household in the tee - totaling State
of Maine and having recovered from a serious lung disease , did not smoke cigars or drink alcohol , but these were essential after - dinner activities for most
men at the time . Billiards , however , was among Stanley 's most cherished pastimes . The layout was also determined by air circulation .
</item 17>

<item 18>
The Stanley Hotel
The Stanley hotel - wikipedia The Stanley hotel Jump to : navigation , search `` Stanley Hotel '' redirects here . For the hotel in Nairobi , Kenya , see
Stanley Hotel , Nairobi . The Stanley Hotel U.S. National Register of Historic Places U.S.
</item 18>

<item 19>
The Stanley Hotel
Room 217 remains the hotel 's most requested accommodation . Film location and arts venue ( edit ) In 1980 , The Shining became the basis for a film adaptation
directed by Stanley Kubrick . Kubrick 's vision for the movie differed from King 's significantly in many ways , including the portrayal of the Overlook Hotel .
The exteriors of Kubrick 's Overlook were supplied by the Timberline Lodge on the slopes of Mt . Hood in Oregon . Inspiration for the interior sets ( erected at
Elstree Studios in England ) came from the 1927 Ahwahnee Hotel in Yosemite National Park . The management of the Timberline Lodge , fearful that guests would
refuse to stay in their Room 217 if it were featured in a horror movie , insisted that Kubrick change the haunted room in the film to Room 237 . In 1997 The
Shining TV series was produced , with the Stanley Hotel as the primary shooting location . A playhouse version of the main building which adorned the lawn of
the Overlook Hotel in the series can be viewed in the basement of the Stanley .
</item 19>

<item 20>
The Stanley Hotel
The layout was also determined by air circulation . The window at the top of the grand stair provides a pleasant breeze across the lobby , French doors in the
state rooms open onto shaded verandas and the two curving staircases connecting the guest corridors prevent stagnant air in the upper floors . Although the
hotel was finally updated with central heating in 1983 , guests still depend on Rocky Mountain breezes for cooling in the summer . Also completed in 1983 , the
hotel 's service tunnel connects the basement level to the staff entrance . It is cut directly through the granite on which the hotel sits . Concert hall ( edit
) The concert hall , east of the hotel , was built by Stanley in 1909 with the assistance of Henry `` Lord Cornwallis '' Rogers , the same architect who
designed his summer cottage . According to popular legend , it was built as a gift for Flora Stanley who was an avid pianist despite her failing eyesight . The
interior is decorated in the same manner as the smaller music room and somewhat resembles that of the Boston Symphony Hall ( McKim , Mead & White , 1900 ) with
which the Stanleys may have been familiar .
</item 20>
=== END ITEM id=122d81071ded93ec ===
