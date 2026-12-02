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

=== ITEM id=a5a10e846b275e7f ===
Gold sentences and facts:
Sentence 0: Sheila Carter is a fictional character from The Young and the Restless and The Bold and the Beautiful , American soap operas on the CBS network . Created by William J. Bell , the role was introduced in 1990 -- by Edward J. Scott -- under the portrayal of Kimberlin Brown , who portrayed the role for many intervals on both soaps until 2006 . That same year , Michelle Stafford took over the role , after Sheila had plastic surgery to look like Phyllis Summers . Brown returned to the role of Sheila on The Bold and the Beautiful , beginning on June 9 , 2017 .
  Fact 0.0: Sheila Carter is a fictional character from The Young and the Restless.
  Fact 0.1: Sheila Carter is a fictional character from The Bold and the Beautiful.
  Fact 0.2: The Young and the Restless and The Bold and the Beautiful are American soap operas on the CBS network.
  Fact 0.3: The character Sheila Carter was created by William J. Bell.
  Fact 0.4: The role of Sheila Carter was introduced in 1990.
  Fact 0.5: The role of Sheila Carter was introduced by Edward J. Scott.
  Fact 0.6: The role of Sheila Carter was introduced under the portrayal of Kimberlin Brown.
  Fact 0.7: Kimberlin Brown portrayed the role of Sheila Carter for many intervals on both soaps until 2006.
  Fact 0.8: In 2006, Michelle Stafford took over the role of Sheila Carter.
  Fact 0.9: Michelle Stafford took over the role after Sheila had plastic surgery to look like Phyllis Summers.
  Fact 0.10: Kimberlin Brown returned to the role of Sheila Carter on The Bold and the Beautiful.
  Fact 0.11: Kimberlin Brown's return to the role of Sheila Carter on The Bold and the Beautiful began on June 9, 2017.
Sentence 1: The role was portrayed by Kimberlin Brown for a total of 16 years . Her first run was on The Young and the Restless from May 1990 to May 20 , 1992 , when the character crossed over to The Bold and the Beautiful from May 21 , 1992 , to October 2 , 1998 , again from May 24 to November 5 , 2002 , and again finally from September 26 to October 10 , 2003 . Despite being a regular cast member on The Bold and the Beautiful , Brown returned to The Young and the Restless for several guest appearances beginning on October 27 , 1992 . Brown departed on November 5 , 1992 , and reappeared for one episode on December 23 , 1992 . She continued making appearance from January 7 to 14 , 1993 , February 19 , 1993 , to March 2 , 1993 , October 11 , 1993 , October 19 to 27 , 1993 , January 12 , 1994 , and February 28 , 1995 , until March 2 , 1995 .
  Fact 1.0: Kimberlin Brown portrayed Sheila Carter for a total of 16 years.
  Fact 1.1: Brown's first run as Sheila Carter was on The Young and the Restless from May 1990 to May 20, 1992.
  Fact 1.2: The character Sheila Carter crossed over to The Bold and the Beautiful from May 21, 1992, to October 2, 1998.
  Fact 1.3: The character Sheila Carter appeared on The Bold and the Beautiful again from May 24 to November 5, 2002.
  Fact 1.4: The character Sheila Carter appeared on The Bold and the Beautiful again finally from September 26 to October 10, 2003.
  Fact 1.5: Brown was a regular cast member on The Bold and the Beautiful.
  Fact 1.6: Despite being a regular cast member on The Bold and the Beautiful, Brown returned to The Young and the Restless for several guest appearances beginning on October 27, 1992.
  Fact 1.7: Brown departed from The Young and the Restless on November 5, 1992.
  Fact 1.8: Brown reappeared on The Young and the Restless for one episode on December 23, 1992.
  Fact 1.9: Brown continued making appearances from January 7 to 14, 1993.
  Fact 1.10: Brown made an appearance on February 19, 1993.
  Fact 1.11: Brown made appearances from February 19, 1993, to March 2, 1993.
  Fact 1.12: Brown made an appearance on October 11, 1993.
  Fact 1.13: Brown made appearances from October 19 to 27, 1993.
  Fact 1.14: Brown made an appearance on January 12, 1994.
  Fact 1.15: Brown made an appearance on February 28, 1995, until March 2, 1995.
Sentence 2: Sheila Carter Kimberlin Brown as Sheila Carter The Young and the Restless character Portrayed by Kimberlin Brown ( 1990 -- ) Michelle Stafford ( 2006 -- 07 ) Duration 1990 -- 98 2002 -- 03 2005 -- 07 2017 -- First appearance May 1990 Created by William J. Bell Introduced by Edward J. Scott ( 1990 , 1992 -- 95 ) Lee Phillip Bell ( 1992 ) Bradley Bell ( 2002 -- 03 ) John F. Smith ( 2005 ) Lynn Marie Latham and Josh Griffith ( 2006 ) Bradley Bell and Michael Minnis ( 2017 ) Crossover appearances The Bold and the Beautiful Classification Present ; regular Profile Other names Sheila Grainger Sheila Forrester Sheila Warwick Sybil Weller Sheila Lovejoy Brenda Harris Jennifer Mitchell Phyllis Newman Betsy Occupation Waitress Executive assistant Nurse Residence Los Angeles , California Michelle Stafford as Sheila Carter ( show ) Family Family Carter Mother Molly Carter Sisters Sarah Smythe Husband Scott Grainger , Sr. ( 1991 -- 92 ) Eric Forrester ( 1993 -- 95 ) James Warwick ( 1997 -- 98 ) Sons Ryder Callahan Daughters Mary Carter Warwick Diana Carter Daisy Carter Granddaughters Lucy Romalotti
  Fact 2.0: Sheila Carter is a character portrayed by Kimberlin Brown from 1990 onward.
  Fact 2.1: Sheila Carter is a character portrayed by Michelle Stafford from 2006 to 2007.
  Fact 2.2: The character Sheila Carter's duration on the soaps covers 1990-98, 2002-03, 2005-07 and 2017 onward.
  Fact 2.3: The character Sheila Carter first appeared in May 1990.
  Fact 2.4: The character Sheila Carter was created by William J. Bell.
  Fact 2.5: The character Sheila Carter was introduced by Edward J. Scott in 1990 and 1992-95.
  Fact 2.6: The character Sheila Carter was introduced by Lee Phillip Bell in 1992.
  Fact 2.7: The character Sheila Carter was introduced by Bradley Bell in 2002-03.
  Fact 2.8: The character Sheila Carter was introduced by John F. Smith in 2005.
  Fact 2.9: The character Sheila Carter was introduced by Lynn Marie Latham and Josh Griffith in 2006.
  Fact 2.10: The character Sheila Carter was introduced by Bradley Bell and Michael Minnis in 2017.
  Fact 2.11: The character Sheila Carter has crossover appearances on The Bold and the Beautiful.
  Fact 2.12: The character Sheila Carter is classified as present and regular.
  Fact 2.13: Sheila Carter's other names include Sheila Grainger, Sheila Forrester, Sheila Warwick, Sybil Weller, Sheila Lovejoy, Brenda Harris, Jennifer Mitchell, Phyllis Newman and Betsy.
  Fact 2.14: Sheila Carter's occupations include waitress, executive assistant and nurse.
  Fact 2.15: Sheila Carter's residence is Los Angeles, California.
  Fact 2.16: Sheila Carter's family is the Carter family.
  Fact 2.17: Sheila Carter's mother is Molly Carter.
  Fact 2.18: Sheila Carter's sister is Sarah Smythe.
  Fact 2.19: Sheila Carter's husband was Scott Grainger, Sr. from 1991 to 1992.
  Fact 2.20: Sheila Carter's husband was Eric Forrester from 1993 to 1995.
  Fact 2.21: Sheila Carter's husband was James Warwick from 1997 to 1998.
  Fact 2.22: Sheila Carter's son is Ryder Callahan.
  Fact 2.23: Sheila Carter's daughters are Mary Carter Warwick, Diana Carter and Daisy Carter.
  Fact 2.24: Sheila Carter's granddaughter is Lucy Romalotti.
  Fact 2.25: Michelle Stafford portrayed Sheila Carter on the show.

Retrieved items:
<item 1>
Sheila Carter
Sheila Carter - Wikipedia Sheila Carter Jump to : navigation , search Sheila Carter Kimberlin Brown as Sheila Carter The Young and the Restless character
Portrayed by Kimberlin Brown ( 1990 -- ) Michelle Stafford ( 2006 -- 07 ) Duration 1990 -- 98 2002 -- 03 2005 -- 07 2017 -- First appearance May 1990 Created by
William J. Bell Introduced by Edward J. Scott ( 1990 , 1992 -- 95 ) Lee Phillip Bell ( 1992 ) Bradley Bell ( 2002 -- 03 ) John F. Smith ( 2005 ) Lynn Marie
Latham and Josh Griffith ( 2006 ) Bradley Bell and Michael Minnis ( 2017 ) Crossover appearances The Bold and the Beautiful Classification Present ; regular
Profile Other names Sheila Grainger Sheila Forrester Sheila Warwick Sybil Weller Sheila Lovejoy Brenda Harris Jennifer Mitchell Phyllis Newman Betsy Occupation
Waitress Executive assistant Nurse Residence Los Angeles , California Michelle Stafford as Sheila Carter ( show ) Family Family Carter Mother Molly Carter
Sisters Sarah Smythe Husband Scott Grainger , Sr.
</item 1>

<item 2>
Sheila Carter
Sheila continues to insinuate herself into Eric 's life , faking a concussion after a catfight with Quinn to manipulate Eric into letting her stay in the
Forrester mansion . Sheila blackmails her ex-husband , James Warwick , into lying about the severity of her condition . Critical reception ( edit ) Sheila is
often considered to be one of the most popular villains in daytime . Kimberlin Brown was nominated for a Daytime Emmy in the role as Outstanding Supporting
Actress in 1993 . With the global success of The Bold and the Beautiful , Sheila is arguably the most recognisable soap opera villain in the world . References
( edit ) ^ Jump up to : `` About Y&R : Who 's Who in Los Angeles - Sheila Carter '' . SoapCental . Retrieved 16 September 2012 . ^ Jump up to : Kroll , Dan J. (
9 July 2005 ) . `` Y&R confirms the return of Kimberlin Brown '' . SoapCentral . Retrieved 16 September 2012 . Jump up ^ `` The Young and the Restless : Friday
, 5th August 2005 '' . CBS.com .
</item 2>

<item 3>
Sheila Carter
Unsourced material may be challenged and removed . ( September 2013 ) ( Learn how and when to remove this template message ) This article 's plot summary may be
too long or excessively detailed . Please help improve it by removing unnecessary details and making it more concise . ( September 2013 ) ( Learn how and when
to remove this template message ) 1990 -- 92 ( edit ) Sheila was introduced on The Young and the Restless in 1990 as she relocated to Genoa City from Michigan .
Sheila was a nurse who worked at Genoa City Memorial Hospital and immediately fell in love with the married Dr. Scott Grainger . Her feelings for Scott quickly
turned from infatuation to obsession . In order to steal him away from his wife Lauren Fenmore , Sheila drugged him and had sex with him , resulting in a
pregnancy . At the same time Lauren also became pregnant by Scott but did n't tell him . When the truth about the father of Sheila 's baby came out , Scott felt
obligated , so he thus divorced Lauren and married Sheila .
</item 3>

<item 4>
Sheila Carter
When asked where her alter - ego may be `` hiding out '' , Brown said : `` I am still getting healthy from my car accident . Right now , Sheila is hiding out in
North Carolina -- playing golf . But do n't worry : Sheila always comes back ! '' In June 2017 , Kimberlin Brown reprised her role as Sheila on The Bold and the
Beautiful . Executive producer Brad Bell announced Brown had been signed to a one - year deal with the serial . Development ( edit ) `` She seduced another
woman 's husband and stole their child ... but if you think that 's bold , hold on tight ... because the hand that rocked The Young and the Restless is now
rocking The Bold and the Beautiful . Sheila lives ... -- CBS promoting Kimberlin Brown 's crossover as Sheila On the topic of Sheila and Lauren 's `` cat fights
'' , Brown said : `` People like cat fights because we can get away with what you ca n't get away with in everyday life . You 're living vicariously through me
.
</item 4>

<item 5>
Sheila Carter
( 1991 -- 92 ) Eric Forrester ( 1993 -- 95 ) James Warwick ( 1997 -- 98 ) Sons Ryder Callahan Daughters Mary Carter Warwick Diana Carter Daisy Carter
Granddaughters Lucy Romalotti Sheila Carter is a fictional character from The Young and the Restless and The Bold and the Beautiful , American soap operas on
the CBS network . Created by William J. Bell , the role was introduced in 1990 -- by Edward J. Scott -- under the portrayal of Kimberlin Brown , who portrayed
the role for many intervals on both soaps until 2006 . That same year , Michelle Stafford took over the role , after Sheila had plastic surgery to look like
Phyllis Summers . Brown returned to the role of Sheila on The Bold and the Beautiful , beginning on June 9 , 2017 . Sheila is known as a villain . A significant
portion of Sheila 's history on both soaps revolves around her long - running conflict with Lauren Fenmore , whom she has attempted to kill on multiple
occasions .
</item 5>

<item 6>
Sheila Carter
CBS.com . Retrieved 16 September 2012 . Jump up ^ `` The Young and the Restless : Wednesday , 11th January 2006 '' . CBS.com . Retrieved 16 September 2012 .
Jump up ^ `` The Young and the Restless : Thursday , 28th December 2006 '' . CBS.com . Retrieved 16 September 2012 . Jump up ^ `` Michelle Stafford Playing
Sheila Carter on The Young and the Restless '' . She Knows Soaps . Retrieved 16 September 2012 . Jump up ^ Kimberlin Brown ( 2007 ) . KB Interview Nov 2007 .
KOUS News . Retrieved 16 September 2012 . Jump up ^ `` The Young and the Restless : Friday , 9th February 2007 '' . CBS.com . Retrieved 16 September 2012 . Jump
up ^ Kerr , Luke ( 28 August 2009 ) . `` Could Kimberlin Brown Return to B&B ? '' . Daytime Confidential . Retrieved 16 September 2012 .
</item 6>

<item 7>
Sheila Carter
Picking up a discarded newspaper in an area diner , she read about an opening working as a company nurse for the Forresters in Los Angeles . She left Wisconsin
to travel to California . Meanwhile , Lauren is reunited with Scott and her real son , Scott Jr . 1992 -- 98 ( edit ) In 1992 , Sheila is reintroduced on The
Bold and the Beautiful and she quickly worms her way into fashion CEO Eric Forrester ( John McCook ) 's life by becoming the company nurse at Forrester
Creations in Los Angeles , as well as working as Rick Forrester 's nanny ( after staging an accident that leaves the former nanny , Judy , hospitalized , and
later threatening Judy and her family ) . Sheila and Eric fall in love and are eventually engaged , which angers Eric 's ex-wife Stephanie Forrester ( Susan
Flannery ) , who suspects Sheila is a gold digger and a liar . To Sheila 's dismay , Eric 's most recent ex-wife Brooke Logan Forrester ( Katherine Kelly Lang )
is pregnant with a child that may either belong to Eric or his son Ridge Forrester ( Ronn Moss ) .
</item 7>

<item 8>
Sheila Carter
Having herself had plastic surgery to resemble Lauren , Sarah holds both Phyllis and Lauren responsible for her sister 's death . Sarah devises a plan with
Daisy Carter and Ryder Callahan , Sheila 's twins with Tom Fisher , to take over Lauren 's life and riches . The plan fails , with Lauren shooting and killing
Sarah in self - defense to Sarah 's attempt to fire her gun at Phyllis . In 2012 , a woman claiming to be Daisy 's mother checks her out of a mental institution
, signing the name `` Sheila Carter '' on the release form . Michael has said signature analyzed to see if it fits Sheila 's handwriting , and results turn out
to be inconclusive . 2017 -- ( edit ) Sheila ( Brown ) returns to Los Angeles in June 2017 . When she attempts to leave Katie Logan ( Heather Tom ) 's home
without being noticed , Quinn Forrester ( Rena Sofer ) hears her leaving , immediately asking who she is . Introducing herself as a friend of the Logan family ,
Sheila reveals herself to Katie , making for her assistance in making amends with those she had wronged in Los Angeles .
</item 8>

<item 9>
Sheila Carter
. Daytime Confidential . Retrieved 16 September 2012 . ^ Jump up to : Kroll , Dan J. ( 30 November 2009 ) . `` Is Kimberlin Brown returning to The Young and the
Restless ? '' . SoapCentral . Retrieved 16 September 2012 . Jump up ^ Logan , Michael ( June 9 , 2017 ) . `` Kimberlin Brown Returns to The Bold and the
Beautiful as Supervillain Sheila Carter '' . TV Insider . United States : CBS Interactive . Retrieved June 10 , 2017 . Jump up ^ Logan , Michael ( June 19 ,
2017 ) . `` The Bold and the Beautiful : EP Bradley Bell Answers Our Burning Sheila Carter Questions '' . TV Insider . United States : TVGM Holdings LLC .
Retrieved June 19 , 2017 . Jump up ^ Kimberlin Brown ( 1992 ) . The Bold and the Beautiful May 1992 Promo Sheila . CBS Daytime . Retrieved 7 November 2012 .
Jump up ^ Kimberlin Brown ( 2008 ) .
</item 9>

<item 10>
Sheila Carter
However , that December , the character returned , though not portrayed by Brown , but by Michelle Stafford , who in addition portrayed Phyllis Summers . For
the reason of Brown not returning to the role , the actress said : `` I had a bad accident last year , and when they wanted me back in November , I really could
n't go at that time , and that 's why I came back looking like somebody else . '' Stafford only portrayed the role for two months until February 9 , 2007 , when
Sheila was shot by her longtime enemy Lauren Fenmore and presumed dead . In 2009 , reports speculated that Brown would reprise the role again on The Bold and
the Beautiful , which was followed by more rumors speculating a return to The Young and the Restless . `` I actually got a call from ( B&B head writer and
executive producer ) Brad Bell a while back asking if I 'd be interested in coming back , and I said , ' Sure ! ' The thing with daytime is that the storylines
are ( written ) so far in advance , you just never know when ( you might be needed ) , '' Brown said at the time .
</item 10>

<item 11>
Sheila Carter
J. Forrester Alexandria Forrester Zende Forrester Dominguez Dino Damiano Ivy Forrester John Forrester Spouses Stephanie Forrester Brooke Logan Sheila Carter
Donna Logan Caroline Spencer Forrester Maggie Forrester Taylor Hayes Macy Alexander Sharpe Darla Einstein Clarke Garrison Antonio Dominguez Amber Moore Deacon
Sharpe Dominick Marone Gabriela Moreno Liam Spencer Caroline Spencer Maya Avant Nicole Avant Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Sheila_Carter&oldid=821858904 '' Categories : The Young and the Restless characters The Bold and the Beautiful
characters Fictional characters from Michigan Fictional characters introduced in 1990 Fictional murderers Fictional nurses Fictional rapists Hidden categories :
Articles needing additional references from September 2013 All articles needing additional references Wikipedia articles with plot summary needing attention
from September 2013 All Wikipedia articles with plot summary needing attention Talk Contents About Wikipedia Italiano Nederlands Edit links This page was last
edited on 23 January 2018 , at 01 : 28 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 11>

<item 12>
Sheila Carter
She has also had conflicts with Stephanie Forrester , Maggie Forrester , Amber Moore , Taylor Hayes , Brooke Logan , Phyllis Summers and Quinn Fuller . Contents
( hide ) 1 Casting and creation 2 Development 3 Storylines 3.1 1990 -- 92 3.2 1992 -- 98 3.3 2002 -- 03 3.4 2005 -- 07 3.5 2010 , 2012 3.6 2017 -- 4 Critical
reception 5 References 6 External links Casting and creation ( edit ) The role was portrayed by Kimberlin Brown for a total of 16 years . Her first run was on
The Young and the Restless from May 1990 to May 20 , 1992 , when the character crossed over to The Bold and the Beautiful from May 21 , 1992 , to October 2 ,
1998 , again from May 24 to November 5 , 2002 , and again finally from September 26 to October 10 , 2003 .
</item 12>

<item 13>
Sheila Carter
and Colleen Daniel and Lily Devon and Hilary `` Nadia 's Theme '' ( hide ) The Young and the Restless characters Present and future characters Ashley Abbott
Billy Abbott Jack Abbott Jill Abbott John Abbott Johnny Abbott Traci Abbott Cane Ashby Charlie Ashby Mattie Ashby Sam Ashby Lily Winters Colin Atkinson Fenmore
Baldwin Michael Baldwin Gloria Abbott Bardwell Jeffrey Bardwell Christine Blair Mariah Copeland Hilary Curtis Lauren Fenmore Kevin Fisher Scotty Grainger Devon
Hamilton Reed Hellstrom Anita Lawson Dina Mergeron Chloe Mitchell Leslie Michaelson Abby Newman Chelsea Lawson Christian Newman Connor Newman Faith Newman Katie
Newman Nicholas Newman Nikki Newman Noah Newman Sharon Newman Summer Newman Victor Newman Victoria Newman Stitch Rayburn Barton Shelby Phyllis Summers Esther
Valentine Paul Williams Neil Winters ( hide ) Past characters Kyle Abbott Kelly Andrews Genevieve Atkinson Avery Bailey Clark Eden Baldwin Isabella Braña
Mackenzie Browning Brad Carlton Colleen Carlton Daisy Carter Sheila Carter Chance Chancellor Katherine Chancellor Joe Clark Matt Clark Greg Foster Dr. Snapper
Foster Sam Gibson Diego Guittierez Nathan Hastings Jana Hawkes J.T.
</item 13>

<item 14>
Sheila Carter
Holding a gun to Stephanie , Sheila has a change of heart when the others step in front of her , and swallows a bottle of poison . Having survived , Sheila is
placed in a psychiatric hospital , under the care of Dr. Brian Carey ( Kin Shriner ) , but does not remain there for long , despite Stephanie 's attempts to
keep her there . Sheila tries to revive her friendship with Brooke , who sides with her at first , but later wants nothing to do with her . She begins dating
neighbor Grant Chambers ( Charles Grant ) , and later her psychiatrist , James Warwick . She continues to see James at this time , and memories of her abusive
childhood are revealed . Sheila confesses that she murdered her father by poisoning him . Sheila meets Maggie Forrester ( Barbara Crampton ) , whom she
befriends . The two are amazed to discover they both have ties to the same family . When Stephanie attempts to take Brooke 's children , however , Sheila
poisons her by replacing her medication with mercury pills , and ultimately frames Maggie for the crime .
</item 14>

<item 15>
Sheila Carter
Snapper Foster Sam Gibson Diego Guittierez Nathan Hastings Jana Hawkes J.T. Hellstrom Juliet Helton Brittany Hodges Cole Howard Diane Jenkins Mamie Johnson
Leanna Love Ronan Malloy Dylan McAvoy Tucker McCall Ryan McNeil Tyler Michaelson Amber Moore Adam Newman Cassie Newman Cassandra Rawlins Gina Roma Daniel
Romalotti Danny Romalotti Luca Santori Deacon Sharpe Marisa Sierras Rex Sterling Heather Stevens Grace Turner Angelina Veneziano Ian Ward Sage Warner Nina
Webster Patty Williams Ricky Williams Hope Wilson Drucilla Winters Malcolm Winters Olivia Winters Character lists 1970s 1980s 1990s 2000s 2011 2012 2013 2014
2015 2016 2017 Newman family Abbott family Chancellor family Barber / Winters family The Bold and the Beautiful Current characters Maya Avant Nicole Avant
Sheila Carter Zende Dominguez Pamela Douglas Eric Forrester Ivy Forrester Rick Forrester Ridge Forrester R.J.
</item 15>

<item 16>
Sheila Carter
The two track Sheila and Amber down . Sheila then flees and holds Eric and Taylor Hayes Forrester ( Hunter Tylo ) hostage at the mansion . But when Brooke walks
into the room , a struggle ensues in which Taylor and Brooke are shot . Brooke survives her wounds , whereas Taylor succumbs ( a few years later , Taylor was
revealed to still be alive ) . Sheila is arrested and subsequently confronted by her daughter , who condemns Sheila 's actions and wants nothing to do with her
. Sheila is jailed for her crimes but soon escapes with the help of a sympathetic warden named Sugar ( Robin Mattson ) . She then kidnaps Ridge and Brooke ,
while on their South American honeymoon . Soon Ridge 's half - brother Nick Marone ( Jack Wagner ) arrives to rescue Ridge but he is soon captured by Sheila as
well . When Ridge and Nick 's father , Massimo , arrives to deliver the ransom , Sheila reveals that she had a baby daughter , Diana , whom she claims to be the
result of the fling she had with Massimo during her previous trip to L.A.
</item 16>

<item 17>
Sheila Carter
Jump up ^ Kimberlin Brown ( 2008 ) . Planet Soap - Sheila & Lauren on Catfights . TV Tropolis . Retrieved 16 September 2012 . ^ Jump up to : Kimberlin Brown (
2008 ) . Planet Soap - Soap Villains Part 1 . TV Tropolis . Retrieved 16 September 2012 . Jump up ^ `` Top 10 Soap Opera Villains of All Time '' .
soaps.about.com . Retrieved 25 August 2014 . Jump up ^ `` Soap opera slimeballs : The best villains '' . www.hlntv.com . Retrieved 25 August 2014 . External
links ( edit ) Sheila Carter biography at SoapCentral The Young and the Restless Cast Present cast members Past cast members Crew William J. Bell Lee Phillip
Bell Mal Young Families Newman Abbott Chancellor Barber / Winters Related articles Genoa City Storylines The Bold and the Beautiful Victor and Nikki Nick and
Sharon J.T.
</item 17>

<item 18>
Sheila Carter
When Massimo tries ( unsuccessfully ) to trick Sheila into handing over the infant , she and Sugar run away . Brooke and Nick are soon rescued ; however , it is
believed that Ridge had been burned to death in the foundry Sheila stashed him in . Soon after , it is revealed that Ridge had survived , and he reunites with
Brooke on the island . 2005 -- 07 ( edit ) Sheila returns to Genoa City ( on The Young and the Restless ) after being unseen for ten years , and begins
terrorizing Lauren once again , by indirectly turning her now - adult son Scott ( Blair Redford ) against her , under the alias Brenda Harris . It is soon
revealed that the woman in the psychiatric hospital who was believed to be Sheila is actually Sugar -- Sheila had tricked her into having plastic surgery in
order to look just like Sheila , and then turned Sugar in to the police . Meanwhile , the real Sheila develops another persona , Jennifer Mitchell , by wearing
a fake nose , wig , and speaking in a British accent . She allies with Tom Fisher ( Roscoe Born ) , who helps her in her scheme to poison Lauren with a necklace
that Scott offers to his mother as a gift .
</item 18>

<item 19>
Sheila Carter
Forrester Steffy Forrester Thomas Forrester Quinn Fuller Brooke Logan Hope Logan Katie Logan Coco Spectra Sally Spectra Shirley Spectra Bill Spencer Caroline
Spencer Liam Spencer Wyatt Spencer Recurring characters Alison Montgomery Justin Barber Bradley Baker Julius Avant Vivienne Avant Saul Feinberg Antonio
Dominguez Thorne Forrester Felicia Forrester Kristen Forrester Bridget Forrester C.J. Garrison Deacon Sharpe Taylor Hayes Donna Logan Sasha Thompson Carter
Walton James Warwick Charlie Webber John Forrester Jarrett Maxwell Mateo Darlita Notable previous characters Ashley Abbott Adam Alexander Macy Alexander Morgan
DeWitt Deveney Dixon Dante Damiano Kimberly Fairchild Lauren Fenmore Aly Forrester Caroline Spencer Darla Einstein Margo Lynley Dayzee Leigh Marcus Forrester
Maggie Forrester Jessica Forrester Phoebe Forrester Stephanie Forrester Clarke Garrison Agnes Jones Whipple Jones Oliver Jones Owen Knight Beth Logan Stephen
Logan Storm Logan Erica Lovejoy Jake Maclaine Mark Maclaine Massimo Marone Jackie Marone Nick Marone Oscar Marone Amber Moore Sally Spectra Bill Spencer Karen
Spencer Danielle Spencer Production crew Executive Producer Bradley Bell Head Writers Bradley Bell Michael Minnis Creators William J.
</item 19>

<item 20>
Sheila Carter
Despite being a regular cast member on The Bold and the Beautiful , Brown returned to The Young and the Restless for several guest appearances beginning on
October 27 , 1992 . Brown departed on November 5 , 1992 , and reappeared for one episode on December 23 , 1992 . She continued making appearance from January 7
to 14 , 1993 , February 19 , 1993 , to March 2 , 1993 , October 11 , 1993 , October 19 to 27 , 1993 , January 12 , 1994 , and February 28 , 1995 , until March 2
, 1995 . In July 2005 , after a 10 - year absence from The Young and the Restless , it was announced that Brown was to reprise the role . At the time , Brown
had been appearing on ABC 's One Life to Live as Paige Miller , and Brown reportedly opted to leave the role when ABC was unable to match the financial terms of
a contract offered to her by CBS . She returned on August 5 , 2005 , and her run ended on January 11 , 2006 .
</item 20>
=== END ITEM id=a5a10e846b275e7f ===

=== ITEM id=d5ddc866eb0fd122 ===
Gold sentences and facts:
Sentence 0: In 2012 , Maryse was featured on the cover of Le Journal de Montréal , and on MDA Show of Strength with The Miz and other celebrities . In 2015 , Ouellet had roles in Sharknado 3 : Oh Hell No ! and in Santa 's Little Helper , the latter starring Ouellet 's husband , The Miz . In the same year , she appeared on the E ! reality television series WAGS . In 2016 , it was announced that Maryse would appear as a main cast member on the sixth season of Total Divas , which prompted her return to WWE . In June 2017 , Maryse along with Miz were cover of the DUB Magazine with a Jeep car . In 2018 , Maryse along with The Miz will star in a reality television series titled Miz & Mrs .
  Fact 0.0: In 2012, Maryse was featured on the cover of Le Journal de Montréal.
  Fact 0.1: In 2012, Maryse was featured on MDA Show of Strength with The Miz.
  Fact 0.2: In 2012, Maryse was featured on MDA Show of Strength with other celebrities.
  Fact 0.3: In 2015, Ouellet had a role in Sharknado 3: Oh Hell No!
  Fact 0.4: In 2015, Ouellet had a role in Santa's Little Helper.
  Fact 0.5: Santa's Little Helper starred Ouellet's husband, The Miz.
  Fact 0.6: In 2015, Ouellet appeared on the E! reality television series WAGS.
  Fact 0.7: In 2016, it was announced that Maryse would appear as a main cast member on the sixth season of Total Divas.
  Fact 0.8: The 2016 announcement prompted Maryse's return to WWE.
  Fact 0.9: In June 2017, Maryse and Miz were on the cover of DUB Magazine with a Jeep car.
  Fact 0.10: In 2018, Maryse and The Miz will star in a reality television series titled Miz & Mrs.
Sentence 1: In late - 2011 , she announced plans for a clothing and jewelry line called House of Maryse , and later began working as a realtor . In November 2016 , she began starring in the reality television series Total Divas on E ! as part of the main cast . She and her husband The Miz will also star in their own reality show titled Miz & Mrs. that will premiere in 2018 .
  Fact 1.0: In late 2011, Maryse announced plans for a clothing and jewelry line called House of Maryse.
  Fact 1.1: Maryse later began working as a realtor.
  Fact 1.2: In November 2016, Maryse began starring in the reality television series Total Divas on E! as part of the main cast.
  Fact 1.3: Maryse and her husband The Miz will also star in their own reality show titled Miz & Mrs.
  Fact 1.4: The reality show Miz & Mrs. will premiere in 2018.

Retrieved items:
<item 1>
Maryse Ouellet
On April 5 , Maryse competed in a 25 - Diva Miss WrestleMania battle royal at WrestleMania XXV , but she was eliminated by Beth Phoenix and the match was won by
Santina Marella ( Santino Marella dressed in drag ) . Maryse made her last appearance on SmackDown on April 24 , retaining her championship against Gail Kim .
As part of the 2009 WWE Draft on April 13 , Maryse was drafted to the Raw brand , and in the process , the Divas Championship became exclusive to Raw . She made
her first appearance as part of the brand on April 27 , teaming with Beth Phoenix , Rosa Mendes , and Jillian Hall in a loss to Santina Marella , Mickie James ,
Brie Bella and Kelly Kelly . Maryse then began feuding with Mickie James after she cost James a number one contender 's battle royal , which was eventually won
by Kelly Kelly , by spraying hairspray in her eyes . The following week , Maryse lost a championship match against Kelly by disqualification , meaning the
championship did not change hands , and won a subsequent rematch by pinfall two weeks later on June 8 .
</item 1>

<item 2>
Maryse Ouellet
On June 4 , at Extreme Rules , Maryse was in Miz 's corner when he won the WWE Intercontinental Championship for the seventh time by defeating Ambrose . In
September , following her pregnancy announcement , Maryse stopped appearing on television . On January 22 , 2018 , in the Raw 25 Years special episode , Maryse
was honored as part of a segment involving women considered legends that contributed to the company 's success , including the Bella Twins , Kelly Kelly ,
Lilian Garcia , Torrie Wilson , Michelle McCool , Terri Runnels , Maria Kanellis and the Hall of Famers Jacqueline and Trish Stratus . Other media ( edit )
Maryse and Miz in July 2016 In April 2007 , she appeared alongside fellow WWE Divas Ashley , Torrie Wilson , Brooke Adams , Layla , and Kelly Kelly in Timbaland
's music video `` Throw It On Me '' featuring The Hives . Ouellet also appeared in the January 2009 issue of Muscle & Fitness , along with Eve Torres and
Michelle McCool . She and John Morrison were interviewed on Eurosport in the same year .
</item 2>

<item 3>
Maryse Ouellet
In 2018 , Maryse along with The Miz will star in a reality television series titled Miz & Mrs . Maryse has appeared in four WWE video games . She made her in -
game debut at WWE Smackdown vs. Raw 2010 , later appearing in WWE Smackdown vs. Raw 2011 , WWE ' 12 , and returned in WWE 2K18 . Filmography ( edit ) Film (
edit ) Year Title Role Notes Octobre Pouilleuse Film debut 2015 Sharknado 3 : Oh Hell No !
</item 3>

<item 4>
Maryse Ouellet
On the January 23 , 2009 episode of SmackDown , Maryse returned and sat at ringside commentating during a Divas ' tag team match . She returned to in - ring
action on February 20 , teaming with Michelle McCool in a win against Maria and Eve Torres , where she pinned Torres . Maryse wrestling during the WrestleMania
XXV event in April 2009 Maryse made her first appearance on Raw on March 2 , as a commentator for a match involving the WWE Women 's Champion Melina , with
Maryse attacking her after the match . The following week , Maryse made her in - ring debut on Raw in a champion vs champion lumberjill match , which she
defeated Melina . The rivalry extended to a tag team match on SmackDown on March 13 , where Melina and Maria defeated McCool and Maryse . On March 27 episode of
SmackDown , Maryse made her first championship defense , losing by disqualification after the returning Gail Kim attacked Maryse and McCool , and thus retained
the championship .
</item 4>

<item 5>
Maryse Ouellet
On March 8 , Maryse became the co-host of NXT , alongside Matt Striker . As part of NXT Redemption , Maryse was involved in several romantic storylines , most
notably with Yoshi Tatsu , Lucky Cannon , and Hornswoggle . In April , DiBiase made an ultimatum to Maryse for her to choose to continue on the NXT or continue
with him . The following week , Maryse chose to continue appearing on NXT , disbanding their alliance in the process . In August , Maryse underwent surgery for
an abdominal hernia and took time off WWE programming . After two months of inactivity , Maryse was released from her WWE contract on October 28 . Independent
circuit ( 2012 ) ( edit ) On October 5 , 2012 , Maryse appeared at the Family Wrestling Entertainment ( FWE ) event Back 2 Brooklyn , performing live commentary
. She began appearing regularly for FWE , where she commentated during women 's matches .
</item 5>

<item 6>
Maryse Ouellet
The Riott Squad SmackDown Male wrestlers Aiden English AJ Styles Alexander Wolfe Andrade Cien Almas Big Cass Big E Cesaro Chris Jericho Daniel Bryan Epico Colón
Eric Young Harper Jeff Hardy Karl Anderson Killian Dain Kofi Kingston Luke Gallows The Miz Primo Colón R - Truth Randy Orton Rowan Rusev Samoa Joe Sheamus
Shelton Benjamin Shinsuke Nakamura Sin Cara Tye Dillinger Xavier Woods Female wrestlers Asuka Billie Kay Becky Lynch Carmella Charlotte Flair Lana Mandy Rose
Naomi Nikki Bella Peyton Royce Sonya Deville Tamina Other on - air talent Maryse Paige Shane McMahon Zelina Vega Stables and tag teams Absolution The Bar The
Club Sanity The IIconics The Bludgeon Brothers The New Day The Usos NXT Male wrestlers Adam Cole Aleister Black Angelo Dawkins Bobby Fish Cezar Bononi Danny
Burch EC3 Fabian Aichner Hanson Johnny Gargano Kassius Ohno Kona Reeves Kyle O'Reilly Lars Sullivan Lio Rush Montez Ford Nick Miller Oney Lorcan Otis Dozovic
Pete Dunne Ricochet Riddick Moss Roderick Strong Rowe Shane Thorne Tino Sabbatelli
</item 6>

<item 7>
Maryse Ouellet
On September 20 , Miz retained the championship over Ziggler . On October 9 , at No Mercy Miz lost the Intercontinental Championship to Ziggler in a title vs
career match when Maryse was banned from the ringside along with The Spirit Squad ( Kenny and Mikey ) , who was contracted by her to help Miz , ending Miz 's
reign at 188 days . On November 8 episode of SmackDown , Maryse went on to speak in Miz 's name due Miz refuse to speak with Daniel Bryan . At that night ,
Maryse accepted Bryan 's offer to Miz face Ziggler the following week for the Intercontinental Championship in the 900th episode of SmackDown . Later that night
, Bryan would state on Talking Smack that if Ziggler successfully retains his championship , The Miz and Maryse would be traded to Raw for someone else . On
November 15 at the 900th episode of SmackDown , Maryse helped Miz to win the championship for the sixth time and also retain it at Survivor Series against Sami
Zayn .
</item 7>

<item 8>
Maryse Ouellet
The couple announced on September 11th episode of RAW that they are expecting their first child . On March 27 , 2018 , Maryse gave birth to their first child ,
a daughter named Monroe Sky Mizanin . In wrestling ( edit ) Finishing moves French Kiss ( Snap DDT , with theatrics ) French TKO ( Heel kick , to the back of
the opponent 's head ) Signature moves Forward Russian legsweep French Pain ( Camel clutch ) Spinning side slam backbreaker Hair - pull facebuster Leg choke
Modified sleeper hold Running knee strike , to the head of a kneeling opponent Wrestlers managed Sylvain Grenier Ryan O'Reilly Deuce ' n Domino Ted DiBiase The
Miz The Spirit Squad ( Kenny and Mikey ) The Miztourage ( Curtis Axel and Bo Dallas ) Entrance themes `` All Summer Long '' by Adam Salkeld `` Lounge Lizard ''
by Emanuel Kallins and Stephen Teller `` Pourquoi ? '' by Jim Johnston Championships and accomplishments ( edit ) Maryse is a two - time Divas Champion Pro
Wrestling Illustrated Ranked No.
</item 8>

<item 9>
Maryse Ouellet
On February 21 episode of SmackDown , Maryse was again hit by Nikki and Natalya backstage during their Falls Count Anywhere match , leading to Maryse attacking
Bella with a lead pipe and causing her to lose the match . On February 28 episode of SmackDown , during the Miz TV segment , Maryse slapped Nikki 's then real -
life boyfriend John Cena , causing Nikki to confront her . On March 7 episode of SmackDown , Maryse and Miz attacked Nikki and Cena after they won a match
against James Ellsworth and Carmella . On March 14 episode of SmackDown , after another showdown between the couples , SmackDown General Manager Daniel Bryan
announced a mixed tag team match at WrestleMania 33 . Maryse and Miz would ultimately lose in what was Maryse 's first match in over six years . On April 10 ,
Maryse was drafted to the Raw brand along with Miz as part of the `` Superstar Shake Up '' , where they made their debut on the same night dressed as Bella and
Cena , before being confronted by the Intercontinental Champion Dean Ambrose .
</item 9>

<item 10>
Maryse Ouellet
Instagram . Retrieved July 26 , 2017 . Jump up ^ Ramos , Dino - Ray ( January 8 , 2018 ) . `` WWE ' Miz & Mrs . ' Docuseries Set At USA Network '' . Deadline .
Retrieved January 9 , 2018 . Jump up ^ Corey , Clayton ( September 2 , 2011 ) . `` Superstar roster revealed for THQ 's `` WWE ' 12 '' `` . WWE.com . Retrieved
April 5 , 2016 . Jump up ^ Linder , Zack ( January 17 , 2014 ) . `` Exclusive interview : Catching up with the lovely and talented Maryse '' . WWE.com . Jump up
^ Zack , Zeigler ( July 5 , 2006 ) . `` Getting to know your Diva Search Contestants : Maryse Ouellet '' . WWE.com . Retrieved May 5 , 2016 . Jump up ^ ``
Maryse Convinces Her Husband to Become Vegetarian For One Week '' . E ! Online .
</item 10>

<item 11>
Maryse Ouellet
Ouellet then started competing in singles and tag team competition , before managing Ted DiBiase , Jr. in December 2007 , and was at ringside when he captured
the FCW Southern Heavyweight Championship . She continued making sporadic appearances in FCW until January 2008 . Early feuds ( 2006 -- 2008 ) ( edit ) On the
September 22 , 2006 episode of SmackDown ! , Ouellet , known as simply Maryse , was shown on the TitanTron welcoming the Montreal viewers in French to the
season premiere of SmackDown ! on the CW Network . Maryse made her first official televised appearance on the May 21 , 2007 episode of Raw to present American
rapper Timbaland 's new music video for the single `` Throw It on Me '' , in which she had appeared . Maryse in 2008 By the time she began appearing regularly
on SmackDown at the beginning of 2008 , she had adopted a snobby attitude and become a villainous character .
</item 11>

<item 12>
Maryse Ouellet
In late - 2011 , she announced plans for a clothing and jewelry line called House of Maryse , and later began working as a realtor . In November 2016 , she
began starring in the reality television series Total Divas on E ! as part of the main cast . She and her husband The Miz will also star in their own reality
show titled Miz & Mrs. that will premiere in 2018 . Contents ( hide ) 1 Early life and career 2 Professional wrestling career 2.1 World Wrestling Entertainment
/ WWE 2.1. 1 Diva Search and developmental territories ( 2006 -- 2007 ) 2.1. 2 Early feuds ( 2006 -- 2008 ) 2.1. 3 Divas Champion ( 2008 -- 2010 ) 2.1. 4
Managing Ted DiBiase and departure ( 2010 -- 2011 ) 2.2 Independent circuit ( 2012 ) 2.3 Return to WWE 2.3.
</item 12>

<item 13>
Maryse Ouellet
She and John Morrison were interviewed on Eurosport in the same year . She also made a special appearance on Redemption Song , which was hosted by WWE wrestler
Chris Jericho , along with Candice Michelle , Mickie James , and Eve Torres . She has also appeared in several newspaper interviews , including Tokyo Headline ,
and was on the cover of Sessions Magazine in October 2010 . In 2012 , Maryse was featured on the cover of Le Journal de Montréal , and on MDA Show of Strength
with The Miz and other celebrities . In 2015 , Ouellet had roles in Sharknado 3 : Oh Hell No ! and in Santa 's Little Helper , the latter starring Ouellet 's
husband , The Miz . In the same year , she appeared on the E ! reality television series WAGS . In 2016 , it was announced that Maryse would appear as a main
cast member on the sixth season of Total Divas , which prompted her return to WWE . In June 2017 , Maryse along with Miz were cover of the DUB Magazine with a
Jeep car .
</item 13>

<item 14>
Maryse Ouellet
She is currently inactive due to her maternity leave . After spending years modeling , including winning Miss Hawaiian Tropic Canada in 2003 , Ouellet was hired
by the professional wrestling promotion WWE in August 2006 , after she participated in the WWE Diva Search competition . She spent time in Ohio Valley Wrestling
and Florida Championship Wrestling , WWE 's developmental territories , before being assigned to the SmackDown brand in 2008 . In December 2008 , Maryse won her
first WWE Divas Championship and held it for seven months , which is the third longest reign in the championship 's history . In April 2009 , she was drafted to
the Raw brand , and won the WWE Divas Championship for the second time in February 2010 , making her the first wrestler to have held the championship on more
than one occasion . In mid-2010 , she became the co-host of NXT and the manager of Ted DiBiase , prior to her release from the company in October 2011 . In
April 2016 , she returned to the company and became the manager of her husband The Miz , managing him to three Intercontinental Championship reigns .
</item 14>

<item 15>
Maryse Ouellet
. TMZ . February 22 , 2014 . Retrieved March 21 , 2014 . Jump up ^ `` The Miz and Maryse are expecting their first child '' . Retrieved March 19 , 2018 . Jump
up ^ Waldman , Jon ( April 25 , 2009 ) . `` Smackdown : UK gets a strong episode of SD ! '' . Slam ! Sports . Canadian Online Explorer . Retrieved February 14 ,
2010 . Jump up ^ David , Stephens ( January 4 , 2010 ) . `` WWE Raw Results -- 1 / 4 / 10 '' . WrestleView . Retrieved April 9 , 2016 . Jump up ^ David ,
Stephens ( May 17 , 2010 ) . `` WWE Raw Results -- 5 / 17 / 10 '' . WrestleView . Retrieved April 9 , 2016 . Jump up ^ Tedesco , Mike ( December 26 , 2008 ) .
</item 15>

<item 16>
Maryse Ouellet
On the June 21 episode of Raw , after Ted DiBiase fired Virgil , Maryse became DiBiase 's new personal assistant . At Money in the Bank , on July 18 , Maryse
accompanied DiBiase in his Money in the Bank ladder match for the WWE Championship contract , which she tried to pick the briefcase , but was stopped by John
Morrison . Along with DiBiase , Maryse was announced as a mentor for Brodus Clay for the fourth season of NXT on November 30 . On Raw , on December 13 , Maryse
was involved in a battle royal to determine the winner of the Diva of the Year Slammy Award , but was eliminated by Natalya . Clay traded his mentors , Maryse
and DiBiase , for Alberto Del Rio on the January 25 , 2011 episode of NXT . In late September 2010 , Maryse was involved in an storyline with Goldust , in which
he stole the Million Dollar Championship from DiBiase , and lost a subsequent mixed tag team match against Goldust and Aksana on October 26 .
</item 16>

<item 17>
Maryse Ouellet
Maryse Ouellet - wikipedia Maryse Ouellet Jump to : navigation , search Maryse Ouellet Ouellet in April 2016 Birth name Maryse Ouellet ( 1983 - 01 - 21 )
January 21 , 1983 ( age 35 ) Montréal , Quebec , Canada Residence Austin , Texas , United States Spouse ( s ) The Miz ( m . 2014 ) Children Professional
wrestling career Ring name ( s ) Maryse Billed height 5 ft 8 in ( 1.73 m ) Billed weight 116 lb ( 53 kg ) Billed from Montreal , Quebec , Canada Trained by Al
Snow Dave Finlay Steve Keirn Tom Prichard Ricky Steamboat Debut August 24 , 2006 Maryse Mizanin ( / məˈriːs / ; née Ouellet ; born January 21 , 1983 ) is a
French Canadian professional wrestler , professional wrestling manager , actress , businesswoman and glamour model currently signed to WWE under the ring name
Maryse , performing on the SmackDown brand as the manager of her real - life husband The Miz .
</item 17>

<item 18>
Maryse Ouellet
9 of the top 50 female wrestlers in the PWI Female 50 in 2009 World Wrestling Entertainment WWE Divas Championship ( 2 times ) Divas Championship Tournament (
2010 ) References ( edit ) ^ Jump up to : Kamchen , Richard . `` Maryse Ouellet '' . Slam ! Sports . Canadian Online Explorer . Retrieved July 4 , 2009 . ^ Jump
up to : `` Maryse Mizanin 's Blog : How The Miz and I Are Preparing for Our Daughter 's Birth '' . Retrieved March 19 , 2018 . ^ Jump up to : `` Maryse 's
profile '' . Ohio Valley Wrestling . Archived from the original on October 27 , 2007 . Jump up ^ `` Maryse '' . WWE . Retrieved December 21 , 2011 . ^ Jump up
to : Kapur , Bob ( December 12 , 2009 ) . `` Maryse answers SLAM ! Wrestling reader questions '' . Slam ! Sports . Canadian Online Explorer . Retrieved December
27 , 2009 .
</item 18>

<item 19>
Maryse Ouellet
Following a hiatus due to the shoot of a WWE film , Maryse returned to WWE television on the June 27 episode of Raw , where she helped Miz to retain his
championship against Kane after she faked an ankle injury . After being drafted to Smackdown as part of the 2016 WWE draft which took place on July 19 , Ouellet
made her first appearance for the brand on July 26 , where she co-hosted a Miz TV segment along her husband before being interrupted by Randy Orton , who
challenged Miz to a non-title match , in which he was subsequently defeated . At Backlash , Maryse successfully helped Miz to retain the Intercontinental
Championship by spraying something at Dolph Ziggler whilst Miz distracted the referee . The following week , SmackDown General Manager Daniel Bryan announced a
rematch for the championship due Maryse 's interference at Backlash . On September 20 , Miz retained the championship over Ziggler .
</item 19>

<item 20>
Maryse Ouellet
She began appearing regularly for FWE , where she commentated during women 's matches . Return to WWE ( edit ) Managing the Miz ( 2016 -- present ) ( edit )
Maryse celebrating along The Miz after winning the Intercontinental Championship at a Raw event in April 2016 On April 4 , 2016 episode of Raw , the episode
after WrestleMania 32 , Maryse returned during a WWE Intercontinental Championship match between the champion Zack Ryder and her husband , The Miz . During the
match , Maryse slapped Ryder 's father , who was in the front row , in order to distract Ryder and allowed Miz to capture the championship for the fifth time ,
thus becoming his manager in the process , where the two then became an on - screen power couple . She formally re-introduced herself three days later on the
April 7 episode of SmackDown before once more helping Miz to retain his championship over Ryder . She then began to cut various promos with Miz as his host
during the `` Miz TV '' segments , while calling themselves the `` It '' Couple .
</item 20>
=== END ITEM id=d5ddc866eb0fd122 ===

=== ITEM id=246798d33a56c3a3 ===
Gold sentences and facts:
Sentence 0: PC Magazine (shortened as PCMag) is an American computer magazine published by Ziff Davis.
  Fact 0.0: PC Magazine is shortened as PCMag.
  Fact 0.1: PC Magazine is an American computer magazine.
  Fact 0.2: PC Magazine is published by Ziff Davis.
Sentence 1:  The magazine focuses on sculpture, its collectors and enthusiasts, but painting and poetry are also frequently featured.
  Fact 1.0: The magazine focuses on sculpture.
  Fact 1.1: The magazine focuses on sculpture collectors.
  Fact 1.2: The magazine focuses on sculpture enthusiasts.
  Fact 1.3: Painting is also frequently featured in the magazine.
  Fact 1.4: Poetry is also frequently featured in the magazine.

Retrieved items:
<item 1>
Guitar World
Guitar World is a monthly music magazine devoted to guitarists, published since July 1980.

 It contains original interviews, album and gear reviews, and guitar and bass tablature of approximately five songs each month.

 The magazine is published 13 times per year (12 monthly issues and a holiday issue).

 Formerly owned by Harris Publications, Future US bought the magazine in 2003.

 In 2012, NewBay Media bought the Music division of Future US.

 The latter company also published a spin-off title, Guitar Legends, each issue of which typically combined past articles from "Guitar World" under a specific
theme.
</item 1>

<item 2>
Lance Ulanoff
Lance Ulanoff is an American tech and social media commentator.

 He is a former Editor-in-Chief of "PCMag.com", "PC Magazine", and Mashable and SVP of Content for PCMag Digital Network, and is now an editor at Mashable.

 He spent nearly two decades in the computer technology publishing industry.

 Previously, he edited PCMag.com, the website for "PC Magazine".

 Ulanoff also writes an award-winning and popular column for the website.
</item 2>

<item 3>
PC Magazine
PC Magazine (shortened as PCMag) is an American computer magazine published by Ziff Davis.

 A print edition was published from 1982 to January 2009.

 Publication of online editions started in late 1994 and continues to this day.
</item 3>

<item 4>
Sculptural Pursuit
Sculptural Pursuit was a quarterly art/literary magazine published by Hammer & Pen Productions, a Denver, Colorado publishing company.

 The magazine focuses on sculpture, its collectors and enthusiasts, but painting and poetry are also frequently featured.
</item 4>

<item 5>
Computer Magazine
Computer Magazine (and their website www.ComputerMagazine.com) is a popular magazine and online news site on computing and technology, offering current news and
reviews of popular and new business and consumer technologies, software, hardware, mobile computing, tablets, PCs, Macs, Windows, Linux, telecom, cellular,
wireless, data, cloud and science news on digital technologies and everything in the "tech-sphere and digi-verse", especially focused on information technology,
devices, software and services and related subjects, such as networking, servers, data centers and corporate data infrastructure technologies, and the Internet.

 Their online site, since 1997, is located at ComputerMagazine.com.

 "Computer Magazine" produces industry instructional and a popular ongoing webcast/podcast talk show and performs evaluations and reviews of IT industry
technology products, hardware, software and services with objective reporting widely respected as independent and objective, and trusted in the industry.
</item 5>

<item 6>
Computer Magazine
"Computer Magazine" is a free publication (in addition to their webcasts and other resources) sponsored by the nonprofit UTCP (United Technology and Computing
Professionals) organization, and as such charges no fees for the publication nor is influenced by advertising, so their reviews are relied on in the industry
and considered unbiased and thorough.

 "Computer Magazine" is one of the early large technology publications and resources available on the web still existent and thriving today and that has
remained independent.

 ComputerMagazine.com is a tech news and resources consolidator that publishes part of the site in a semi-time line/blogging format that is popular among their
wide following of subscriber and non-subscriber readers, allowing readers to respond and comment on various articles.

 Site contributors include many of the well known technology authors, experts and publication sources, content and articles are provided by major technology
syndicators and by external expert technology sources (such as "Computer World", "Information Week", "Network World", "Wired," "Time", etc.)
</item 6>

<item 7>
Page 6
Page 6 (subtitled "Atari Users Magazine", and later known as New Atari User) was an independent British publication aimed at users of Atari home computers.

 It was published between 1982 and 1998.

 The computer magazine supported both the Atari 8-bit family of computers (400/800/XL/XE) and the Atari ST range.
</item 7>

<item 8>
Windows: The Official Magazine
Windows: The Official Magazine is a technology magazine produced by Future plc in association with Microsoft, and published worldwide.

 The title describes itself as "A PC magazine for real life", and contains news, features, guides and reviews designed to show readers how to make better use of
their Windows PC.
</item 8>

<item 9>
AES+F
AES+F is an artist collective of four Russian artists: Tatiana Arzamasova (1955), Lev Evzovich (1958), Evgeny Svyatsky (1957), and Vladimir Fridkes (1956).

 It was first formed as AES Group in 1987 by Arzamasova, Evzovich, and Svyatsky, becoming AES+F when Fridkes joined in 1995.

 The collective works in photography, video, installation, and animation, as well as more traditional media, such as painting, drawing, and sculpture.

 AES+F's early work included performance, installation, painting, and illustration.

 Well known for their monumental video-art installations that Gareth Harris describes as "monumental painting set in motion", AES+F create grand visual
narratives that explore contemporary global values, vices and conflicts.
</item 9>

<item 10>
State (magazine)
State.ie (formerly State Magazine) is an Irish website and formerly a monthly music magazine, which launched in April 2008 and ceased to print in January 2009
having published a total of ten issues.

 The magazine continues online and was voted Best Music Site in 2008 and Best Web Publication in 2010 in the Irish Web Awards.

 Originally the concept of the magazine involved a hard copy of which there was a charge to purchase, however after six issues it was decided to make the
magazine's content free both online and in print.

 The first issue, April 2008, appeared on Irish shelves on 6 March 2008 and featured Michael Stipe of R.E.M. on the cover.

 This immediately garnered comparisons between the new magazine's similarities with "Hot Press" who featured Stipe on their cover at the same time, a move
widely thought to be an attempt by Hot Press to stifle State's status as a serious 'alternative' to the more established local magazine.

 At a price of €5.50, "State" charged €2 more than "Hot Press".
</item 10>

<item 11>
Mary Jo Foley
Mary Jo Foley is an American freelance technology writer, author, podcaster and news editor.

 She regularly writes news, previews, and reviews for Microsoft's strategy, products and technology.

 Foley has been covering news on Microsoft Windows, and previously on Unix-related technology, since 1983, for publications including "ZDNet", "eWeek",
"Baseline", "Redmond magazine" and "PC Magazine".
</item 11>

<item 12>
Exclaim!
Exclaim!

 is a monthly Canadian music magazine that features in-depth coverage of new music across all genres with a special focus on Canadian and cutting-edge artists.

 Content is based on the monthly print publication, which publishes 9 issues per year, distributing over 103,000 copies to over 2,600 locations across Canada.

 The magazine has an average of 361,200 monthly readers.

 Their website, exclaim.ca, has an average of 675,000 unique visitors a month.
</item 12>

<item 13>
SexIs
SexIs Magazine is a quarterly print publication and daily webzine devoted to sex and sexual culture, founded in 2008 by Web Merchants, parent company of sex toy
e-tailer EdenFantasys.com.

 The first print issue debuted in November 2009, distributed nationwide as an insert in "BUST magazine".

 The website publishes articles, columns, video presentations and news items daily.
</item 13>

<item 14>
Shape (magazine)
Shape is a monthly English language fitness magazine started by Weider Publications in 1981, founded by Christine MacIntyre (a pioneer in women's free weight
fitness) and became the number one women's fitness magazine.

 At that time, Weider Enterprises consisted primarily of the bodybuilding magazine "Muscle & Fitness".

 Joe Weider and Christine MacIntyre had differing views of how to present "Shape", Weider endorsing a less journalistic and more commercial approach to
articles, MacIntyre endorsing a more academic, doctor-based magazine.

 Weider also endorsed a sexier approach to editorial while MacIntyre endorsed a healthier look for women, eschewing sexiness in the models and the copy.

 MacIntyre largely won that battle, editing a magazine that required that every byline have an advanced medical degree, that cover models should look healthy
rather than sexy, and that sexist language be avoided.

 Christine MacIntyre was the editor-in-chief until her death in 1988.

 Tara Kraft is the current editor-in-chief.

 "Shape" found a readership based on that formula.
</item 14>

<item 15>
Popular Science
Popular Science (also known as PopSci) is an American bi-monthly magazine carrying popular science content, which refers to articles for the general reader on
science and technology subjects.

 "Popular Science" has won over 58 awards, including the American Society of Magazine Editors awards for its journalistic excellence in both 2003 (for General
Excellence) and 2004 (for Best Magazine Section).

 With roots beginning in 1872, "Popular Science" has been translated into over 30 languages and is distributed to at least 45 countries.
</item 15>

<item 16>
Computer Magazine
as well as "Computer Magazine" staff writers, and is currently managed and edited by the industry veteran Christopher Swearingin an MCSE and former CIO and
regarded author as well as contributor/reporter for "Computer Magazine" and other publications.
</item 16>

<item 17>
ST/Amiga Format
ST Amiga Format was a computer magazine that covered the Atari ST and Amiga computers.

 It was published by Future plc to cover the ever growing market for the, then-new, 16-bit home computers.

 Issues were equally balanced with coverage for both Commodore Amiga and Atari ST systems.

 Issue 1 included a main feature 'ST or Amiga?

 The Choice is Yours', where the pros and cons for each machine was examined.
</item 17>

<item 18>
V3 Gaming PC
V3 Gaming PC is a manufacturer of custom-built personal computers headquartered in Lomita, California.

 The company, founded in 2010 by industry veterans, touts compatibility with 3D gaming technologies such as NVIDIA 3D Vision as a selling point for its
products.

 V3 Gaming PC computers are specifically designed for the gaming and enthusiast markets, and offer different levels of performance for different usage
environments and price segments.

 V3 offers several different models of desktop computers ranging from full-tower systems to small form factor mini-PCs, all of which are liquid-cooled.

 The company also has a range of laptop computers with high-end gaming hardware and full HD displays.

 In the company's review guide, sent to technology publications along with computer samples, they state that they are developing several component-level
products, though none appear to be available at this time.
</item 18>

<item 19>
Computer Press Association
Founded in 1983, the Computer Press Association (CPA) was established to promote excellence in the field of computer journalism.

 The association was composed of working editors, writers, producers, and freelancers who covered issues related to computers and technology.

 The CPA conducted the annual Computer Press Awards, which was the preeminent editorial awards of the computer and technology media.

 The CPA Awards honored outstanding examples in print, broadcast and electronic media.

 Awards were given for print publications, such as PC Magazine; online news media, such as Newsbytes News Network (both were multiple winners); individual
columns and features by well-known journalists such as Steven Levy (author of “”); broadcast awards such as “Best Radio Program”; as well as book awards in
categories such as Best Product Specific Book.

 CPA President Jeff Yablon (1994-1996) developed an updated code of ethics for technology journalists that was adopted by many major trade show groups, most
notably Bruno Blenheim.

 The Computer Press Association disbanded in 2000.
</item 19>

<item 20>
Astrobiology Magazine
Astrobiology Magazine (exploring the solar system and beyond), or Astrobiology Mag, is an American NASA-sponsored international online popular science magazine
containing popular science content, which refers to articles for the general reader on science and technology subjects.

 The magazine reports on missions of NASA and other space agencies, as well as presents news of relevant research conducted by various institutions,
universities, and non-profit groups.

 In addition, the magazine provides a forum through which researchers and the general public can oversee the progress made in fields of study that are
associated with the science of astrobiology.

 According to Phys.org, the magazine has a "vast archive of stories covering a broad array of topics ... [and] covers science and nature topics relevant to
space, innovation and biology, with an emphasis on the existence, detection and exploration of life in the universe".

 The magazine was created by Helen Matsos, presently Chief Editor and Executive Producer, and began publication in 2000.
</item 20>
=== END ITEM id=246798d33a56c3a3 ===
