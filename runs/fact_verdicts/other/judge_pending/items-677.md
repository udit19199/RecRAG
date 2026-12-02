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

=== ITEM id=c66e5ca3370cfe0d ===
Gold sentences and facts:
Sentence 0: Starting at 500 million Population ( in billions ) 0.5 8 Year 1500 1804 1927 2024 Years elapsed 304 123 47 50
  Fact 0.0: The starting value is 500 million.
  Fact 0.1: The population values, in billions, are 0.5 and 8.
  Fact 0.2: The year values are 1500, 1804, 1927 and 2024.
  Fact 0.3: The years elapsed values are 304, 123, 47 and 50.

Retrieved items:
<item 1>
World population
Milestones by the billions ( edit ) Main article : World population milestones World population milestones in billions Population 5 6 7 8 9 Year 1804 1927 1960
1999 2011 2024 2042 Years elapsed -- -- 123 33 14 13 12 12 13 18 It is estimated that the world population reached one billion for the first time in 1804 . It
was another 123 years before it reached two billion in 1927 , but it took only 33 years to reach three billion in 1960 . Thereafter , the global population
reached four billion in 1974 , five billion in 1987 , six billion in 1999 and , according to the United States Census Bureau , seven billion in March 2012 . The
United Nations , however , estimated that the world population reached seven billion in October 2011 . According to current projections , the global population
will reach eight billion by 2024 , and will likely reach around nine billion by 2042 . Alternative scenarios for 2050 range from a low of 7.4 billion to a high
of more than 10.6 billion .
</item 1>

<item 2>
World population
Archived from the original on May 11 , 2009 . Retrieved 2013 - 07 - 26 . Jump up ^ Lutz , Wolfgang ; Sanderson , Warren ; Scherbov , Sergei ( 1997 - 06 - 19 ) .
`` Doubling of world population unlikely '' . Nature . 387 ( 6635 ) : 803 -- 805 . doi : 10.1038 / 42935 . PMID 9194559 . Retrieved 2012 - 10 - 23 . ^ Jump up
to : `` World faces ' perfect storm ' of problems by 2030 , chief scientist to warn '' . The Guardian . March 18 , 2009 . Retrieved February 18 , 2013 . Jump up
^ Jowit , Juliette ( October 23 , 2011 ) . `` Paul Ehrlich , a prophet of global population doom who is gloomier than ever '' . The Guardian . London .
Retrieved July 22 , 2013 .
</item 2>

<item 3>
World population
October 12 , 1999 . Retrieved August 1 , 2010 . Jump up ^ `` Population Growth over Human History '' . University of Michigan . January 4 , 2006 . Archived from
the original on July 24 , 2011 . Retrieved March 9 , 2013 . ^ Jump up to : Figures include the former Soviet countries in Europe . Caselli , Graziella ;
Gillaume Wunsch ; Jacques Vallin ( December 20 , 2005 ) . Demography : Analysis and Synthesis , Four Volume Set : A Treatise in Population . Academic Press . p.
42 . ISBN 978 - 0 - 12 - 765660 - 1 . ^ Jump up to : `` UN report -- 2004 data '' ( PDF ) . Archived from the original ( PDF ) on February 5 , 2016 . Retrieved
August 1 , 2010 . Jump up ^ `` World Population Prospects The 2015 Revision '' ( PDF ) . Jump up ^ `` The World at Six Billion '' . UN Population Division .
</item 3>

<item 4>
World population
At the founding of the Ming Dynasty in 1368 , China 's population was reported to be close to 60 million ; toward the end of the dynasty in 1644 , it may have
approached 150 million . England 's population reached an estimated 5.6 million in 1650 , up from an estimated 2.6 million in 1500 . New crops that were brought
to Asia and Europe from the Americas by Portuguese and Spanish colonists in the 16th century are believed to have contributed to population growth . Since their
introduction to Africa by Portuguese traders in the 16th century , maize and cassava have similarly replaced traditional African crops as the most important
staple food crops grown on the continent . The pre-Columbian North American population probably numbered somewhere between 2 million and 18 million . Encounters
between European explorers and populations in the rest of the world often introduced local epidemics of extraordinary virulence . According to the most extreme
scholarly claims , as many as 90 % of the Native American population of the New World died due to Old World diseases such as smallpox , measles and influenza .
</item 4>

<item 5>
World population
Jump up ^ Carrington , Damien ( September 18 , 2014 ) . `` World population to hit 12bn in 2100 -- with 70 % chance of continuous rise '' . The Guardian .
Retrieved September 21 , 2014 . Jump up ^ Gerland , P. ; Raftery , A.E. ; Ev Ikova , H. ; Li , N. ; Gu , D. ; Spoorenberg , T. ; Alkema , L. ; Fosdick , B.K. ;
Chunn , J. ; Lalic , N. ; Bay , G. ; Buettner , T. ; Heilig , G.K. ; Wilmoth , J. ( September 14 , 2014 ) . `` World population stabilization unlikely this
century '' . Science . AAAS. 346 ( 6206 ) : 234 -- 7 . Bibcode : 2014Sci ... 346 ... 234G . doi : 10.1126 / science. 1257469 . ISSN 1095 - 9203 . PMC 4230924 .
</item 5>

<item 6>
World population
Projected figures vary depending on underlying statistical assumptions and the variables used in projection calculations , especially the fertility variable .
Long - range predictions to 2150 range from a population decline to 3.2 billion in the `` low scenario '' , to `` high scenarios '' of 24.8 billion . One
extreme scenario predicted a massive increase to 256 billion by 2150 , assuming the global fertility rate remained at its 1995 level of 3.04 children per woman
; however , by 2010 the global fertility rate had declined to 2.52 . There is no estimation for the exact day or month the world 's population surpassed one or
two billion . The points at which it reached three and four billion were not officially noted , but the International Database of the United States Census
Bureau placed them in July 1959 and April 1974 respectively . The United Nations did determine , and commemorate , the `` Day of 5 Billion '' on July 11 , 1987
, and the `` Day of 6 Billion '' on October 12 , 1999 . The Population Division of the United Nations declared the `` Day of 7 Billion '' to be October 31 ,
2011 .
</item 6>

<item 7>
World population
Early estimates for the population of the world date to the 17th century : William Petty in 1682 estimated world population at 320 million ( modern estimates
ranging close to twice this number ) ; by the late 18th century , estimates ranged close to one billion ( consistent with modern estimates ) . More refined
estimates , broken down by continents , were published in the first half of the 19th century , at 600 to 1000 million in the early 1800s and at 800 to 1000
million in the 1840s . Antiquity and Middle ages ( edit ) Main articles : Classical demography and Medieval demography Estimates of the population of the world
at the time agriculture emerged in around 10,000 BC have ranged between 1 million and 15 million . Even earlier , genetic evidence suggests humans may have gone
through a population bottleneck of between 1,000 and 10,000 people about 70,000 BC , according to the Toba catastrophe theory . By contrast , it is estimated
that around 50 -- 60 million people lived in the combined eastern and western Roman Empire in the 4th century AD .
</item 7>

<item 8>
World population
However , after 2024 , it is unlikely that there will be another doubling of the global population in the 21st century . Historic chart showing the periods of
time the world population has taken to double , from 1700 to 2000 Starting at 500 million Population ( in billions ) 0.5 8 Year 1500 1804 1927 2024 Years
elapsed 304 123 47 50 Starting at 375 million Population ( in billions ) 0.375 0.75 1.5 6 Year 1171 1715 1881 1960 1999 Years elapsed 544 166 79 39
Overpopulation ( edit ) Main articles : Human overpopulation and Malthusian catastrophe Predictions of scarcity ( edit ) Greater Los Angeles lies on a coastal
mediterranean savannah with a small watershed that is able to support at most one million people on its own water ; as of 2015 , the area has a population of
over 18 million . Researchers predict that similar cases of resource scarcity will grow more common as the world population increases .
</item 8>

<item 9>
World population
2 % ) 4,051 ( 37.6 % ) 644 ( 6.0 % ) 747 ( 6.9 % ) 510 ( 4.7 % ) 69 ( 0.6 % ) 2100 10,854 4,712 ( 43.4 % ) 4,185 ( 38.6 % ) 639 ( 5.9 % ) 736 ( 6.8 % ) 513 (
4.7 % ) 70 ( 0.6 % ) Mathematical approximations ( edit ) In 1975 , Sebastian von Hoerner proposed a formula for population growth which represented hyperbolic
growth with an infinite population in 2025 . The hyperbolic growth of the world population observed until the 1970s was later correlated to a non-linear second
order positive feedback between demographic growth and technological development .
</item 9>

<item 10>
World population
Improved material conditions led to the population of Britain increasing from 10 million to 40 million in the 19th century . The population of the United
Kingdom reached 60 million in 2006 . The United States saw its population grow from around 5.3 million in 1800 to 106 million in 1920 , exceeding 307 million in
2010 . The first half of the 20th century in Imperial Russia and the Soviet Union was marked by a succession of major wars , famines and other disasters which
caused large - scale population losses ( approximately 60 million excess deaths ) . After the collapse of the Soviet Union , Russia 's population declined
significantly -- from 150 million in 1991 to 143 million in 2012 -- but by 2013 this decline appeared to have halted . Many countries in the developing world
have experienced extremely rapid population growth since the early 20th century , due to economic development and improvements in public health . China 's
population rose from approximately 430 million in 1850 to 580 million in 1953 , and now stands at over 1.3 billion .
</item 10>

<item 11>
World population
The transition from hyperbolic growth to slower rates of growth is related to the demographic transition . According to the Russian demographer Sergey Kapitsa ,
the world population grew between 67,000 BC and 1965 according to the following formula : N = C τ arccot ⁡ T 0 − T τ ( \ displaystyle N = ( \ frac ( C ) ( \ tau
) ) \ operatorname ( arccot ) ( \ frac ( T_ ( 0 ) - T ) ( \ tau ) ) ) where N is current population T is the current year C = ( 1.86 ± 0.01 ) 10 T = 2007 ± 1 τ
( \ displaystyle \ tau ) = 42 ± 1 Years for world population to double ( edit ) According to linear interpolation and extrapolation of UNDESA population
estimates , the world population has doubled , or will double , in the years listed in the tables below ( with two different starting points ) . During the 2nd
millennium , each doubling took roughly half as long as the previous doubling , fitting the hyperbolic growth model mentioned above .
</item 11>

<item 12>
World population
World population - wikipedia World population Jump to : navigation , search An editor has expressed concern that this article may have a number of irrelevant
citations . Please help improve this article by verifying these references and challenge any that are not reliable or do not support the article . ( March 2016
) ( Learn how and when to remove this template message ) World population estimates from 1800 to 2100 , based on `` high '' , `` medium '' and `` low '' United
Nations projections in 2015 and UN historical estimates for pre-1950 data Population growth graph generated with data supplied by World Bank , via Google World
population percentage by country In demographics , the world population is the total number of humans currently living , and was estimated to have reached 7.6
billion as of March 2018 . World population has experienced continuous growth since the end of the Great Famine of 1315 -- 17 and the Black Death in 1350 , when
it was near 370 million . The highest population growth rates -- global population increases above 1.8 % per year -- occurred between 1955 and 1975 , peaking to
2.06 % between 1965 and 1970 .
</item 12>

<item 13>
World population
Wallace , of Edinburgh , conjectured it might amount to 1000 millions , and this number has since generally been adopted who have noticed the subject ; '' The
Monthly Magazine 4 ( July -- December 1797 ) , p. 167 . Jump up ^ 600 million : Simon Gray , The Happiness of States ( 1818 ) , p. 356 . 800 million : Gordon
Hall , Samuel Newell , The Conversion of the World ( 1818 ) , p. 10 . 800 to 1000 million : John Redman Coxe , Considerations Respecting the Recognition of
Friends in Another World ( 1845 ) , p. 21 ( footnote with references ) . Jump up ^ Luc - Normand Tellier ( 2009 ) . Urban world history : an economic and
geographical perspective . PUQ via Google Books . p. 26 . ISBN 2 - 7605 - 1588 - 5 . Jump up ^ Ralph Thomlinson , 1975 , Demographic Problems : Controversy over
population control , 2nd Ed.
</item 13>

<item 14>
World population
758 254 1,534 577 193 187 14.2 1960 3,018 285 1,687 606 221 204 15.8 1965 3,322 322 1,875 635 254 219 17.5 1970 3,682 366 2,120 657 288 231 19.7 4,061 416 2,378
677 326 242 21.5 1980 4,440 478 2,626 694 365 254 23.0 1985 4,853 550 2,897 708 406 267 24.9 5,310 632 3,202 721 447 281 27.0 1995 5,735 720 3,475 728 487 296
29.1 2000 6,127 814 3,714 726 527 314 31.1 2005 6,520 920 3,945 729 564 329 33.4 6,930 1,044 4,
</item 14>

<item 15>
World population
Jump up ^ `` 2006 report highlights '' ( PDF ) . United Nations . Retrieved August 1 , 2010 . Jump up ^ `` UN population estimates and projections , database
query , August 2009 '' . United Nations . March 11 , 2009 . Retrieved August 1 , 2010 . Jump up ^ Randers , Jorgen ( 2012 ) . 2052 : A Global Forecast for the
Next Forty Years . Vermont : Chelsea Green Publishing . p. 62 . Jump up ^ World population to keep growing this century , hit 11 billion by 2100 . UWToday .
September 18 , 2014 ^ Jump up to : `` World Population Prospects : The 2008 Revision '' ( PDF ) . Population Division of the Department of Economic and Social
Affairs of the United Nations Secretariat . June 2009 . Retrieved June 20 , 2013 . Jump up ^ `` The World at Six Billion '' . United Nations . October 12 , 1999
. Retrieved August 1 , 2010 .
</item 15>

<item 16>
World population
The human population has been growing rapidly since the mid-1800s . In May 2008 , the price of grain was pushed up severely by the increased cultivation of
biofuels , the increase of world oil prices to over $140 per barrel ( $880 / m ) , global population growth , the effects of climate change , the loss of
agricultural land to residential and industrial development , and growing consumer demand in the population centres of China and India . Food riots subsequently
occurred in some countries . However , oil prices then fell sharply . Resource demands are expected to ease as population growth declines , but it is unclear
whether mass food wastage and rising living standards in developing countries will once again create resource shortages . David Pimentel , professor of ecology
and agriculture at Cornell University , estimates that the sustainable agricultural carrying capacity for the United States is about 200 million people ; its
population as of 2015 is over 300 million . In 2009 , the UK government 's chief scientific advisor , Professor John Beddington , warned that growing
populations , falling energy reserves and food shortages would create a `` perfect storm '' of shortages of food , water , and energy by 2030 .
</item 16>

<item 17>
World population
000 BC < 0.015 0 0 10,000 BC 8000 BC 5 6500 BC 5 5000 BC 5 4000 BC 7 3000 BC 14 2000 BC 27 1000 BC 50 7 33 9 500 BC 100 14 66 16 AD 1 200 23 141 28 1000 400 70
269 50 8 1500 458 86 243 84 39 1600 580 114 339 111 10 1700 682 106 436 125 10 1750 791 106 502 163 16 1800 1,000 107 656 203 24 7 1850 1,262 111 809 276 38 26
1900 1,650 133 947 408 74 82 6 1950 2,525 229 1,394 549 169 172 12.7 1955 2,758 254 1,534 577 193 187 14.
</item 17>

<item 18>
World population
One of many independent mathematical models supports the lower estimate , while a 2014 estimate forecasts between 9.3 and 12.6 billion in 2100 , and continued
growth thereafter . Some analysts have questioned the sustainability of further world population growth , highlighting the growing pressures on the environment
, global food supplies , and energy resources . UN ( medium variant -- 2012 revision ) and US Census Bureau ( June 2015 ) estimates Year UN est . ( millions )
Difference USCB est . ( millions ) Difference 2005 6,514 -- 6,473 -- 6,916 402 6,866 393 2015 7,324 408 7,256 390 2020 7,717 393 7,643 380 2025 8,083 366 8,007
363 2030 8,425 342 8,341 334 2035 8,743 318 8,646 306 2040 9,039 296 8,926 280 2045 9,308 269 9,180 254 2050 9,551 243 9,
</item 18>

<item 19>
World population
The vertical axis is logarithmic and is in millions of people . Population size fluctuates at differing rates in differing regions . Nonetheless , population
growth is the long - standing trend on all inhabited continents , as well as in most individual states . During the 20th century , the global population saw its
greatest increase in known history , rising from about 1.6 billion in 1900 to over 6 billion in 2000 . A number of factors contributed to this increase ,
including the lessening of the mortality rate in many countries by improved sanitation and medical advances , and a massive increase in agricultural
productivity attributed to the Green Revolution . In 2000 , the United Nations estimated that the world 's population was growing at an annual rate of 1.14 % (
equivalent to around 75 million people ) , down from a peak of 88 million per year in 1989 . By 2000 , there were approximately ten times as many people on
Earth as there had been in 1700 .
</item 19>

<item 20>
World population
The world population has grown by over four billion since the beginning of the Green Revolution , but food production has so far kept pace with population
growth . Most scholars believe that , without the Revolution , there would be greater levels of famine and malnutrition than the UN presently documents .
However , neo-Malthusians point out that fossil fuels provided the energy for the Green Revolution , in the form of natural gas - derived fertilizers , oil -
derived pesticides , and hydrocarbon - fueled irrigation , and that many crops have become so genetically uniform that a crop failure in any one country could
potentially have global repercussions . In 2004 , a meta - analysis of 70 quantitative studies estimating a sustainable limit to the world population generated
a meta - estimate of 7.7 billion people . Graph of the global human population from 10,000 BC to AD 2000 , from the US Census Bureau . The graph shows the
extremely rapid growth in the world population that has taken place since the 18th century . The human population has been growing rapidly since the mid-1800s .
</item 20>
=== END ITEM id=c66e5ca3370cfe0d ===

=== ITEM id=05779c90306fc12b ===
Gold sentences and facts:
Sentence 0: The Curse of Oak Island follows brothers Marty and Rick Lagina , originally from Kingsford , Michigan , through their efforts to find the speculated treasure or historical artifacts believed to be on Oak Island . The series discusses the history of the island , recent discoveries , theories , and prior attempts to investigate the site . Areas of interest include the `` Money Pit '' , Borehole 10 - x , Smith 's Cove , `` Nolan 's Cross '' , the `` Hatch '' , the `` Watchtower '' and the `` Swamp '' .
  Fact 0.0: The Curse of Oak Island is a series.
  Fact 0.1: The Curse of Oak Island follows brothers Marty and Rick Lagina.
  Fact 0.2: Marty and Rick Lagina are originally from Kingsford, Michigan.
  Fact 0.3: The Curse of Oak Island follows the Laginas' efforts to find the speculated treasure or historical artifacts believed to be on Oak Island.
  Fact 0.4: The series discusses the history of Oak Island.
  Fact 0.5: The series discusses recent discoveries on Oak Island.
  Fact 0.6: The series discusses theories about Oak Island.
  Fact 0.7: The series discusses prior attempts to investigate the site on Oak Island.
  Fact 0.8: Areas of interest in the series include the "Money Pit".
  Fact 0.9: Areas of interest in the series include Borehole 10-x.
  Fact 0.10: Areas of interest in the series include Smith's Cove.
  Fact 0.11: Areas of interest in the series include "Nolan's Cross".
  Fact 0.12: Areas of interest in the series include the "Hatch".
  Fact 0.13: Areas of interest in the series include the "Watchtower".
  Fact 0.14: Areas of interest in the series include the "Swamp".

Retrieved items:
<item 1>
The Curse of Oak Island
61 17 `` A Family Album '' February 27 , 2018 ( 2018 - 02 - 27 ) 1.98 The episode includes accounts of activities on the Oak Island by the McGinnis family ,
descendants of Samuel Ball , William Chappell 's family , the Restall Family and the family of Robert Dunfield . The Blankenship / Nolan disputes on Oak Island
are discussed . The episode ends with a short history of the Lagina brothers ' interest in Oak Island . Note : This episode is a special . 62 18 `` Amazing
Discoveries '' March 6 , 2018 ( 2018 - 03 - 06 ) 2.89 The gem in the Jewelry fragment found on the island is a Rhodolite Garnet stone of small value . The
drilling obstruction in the `` money pit '' borehole is determined by divers to be a granite boulder . References ( edit ) ^ Jump up to : `` Shows A-Z - curse
of oak island , the on history '' . The Futon Critic . Retrieved December 6 , 2017 .
</item 1>

<item 2>
The Curse of Oak Island
S. Wild West Tech The XY Factor Upcoming Blue Book The Commanders Retrieved from ``
https://en.wikipedia.org/w/index.php?title=The_Curse_of_Oak_Island&oldid=832882458 '' Categories : 2014 American television series debuts History ( U.S. TV
channel ) original programs English - language television programs 2010s American television series Television shows set in Nova Scotia Oak Island Hidden
categories : Use mdy dates from August 2014 Talk Contents About Wikipedia Français Latviešu Română Русский Edit links This page was last edited on 28 March 2018
, at 14 : 10 . About Wikipedia
</item 2>

<item 3>
The Curse of Oak Island
History Channel . Retrieved January 4 , 2014 . Jump up ^ Matthes , Ilsa ( February 8 , 2014 ) . `` Treasure or Money Pit ? : History Channel Star Visits
Escanaba School '' . Daily Press . Escanaba , Michigan . Jump up ^ Conaton , Chris ( January 5 , 2014 ) . `` ' The Curse of Oak Island ' : Slow Going '' .
PopMatters . Retrieved January 6 , 2014 . Jump up ^ `` History Channel 's Curse of Oak Island gets film funding for Season 4 '' . The Chronicle Herald . 2016 -
08 - 02 . Retrieved 2016 - 08 - 02 . Jump up ^ Facebook , `` Curse of Oak Island '' . Accessed October 6 , 2017 . Jump up ^ `` Sunday Cable Ratings : ' Real
Housewives of Atlanta ' Wins Night , ' Blood , Sweat & Heels ' , ' Ax Men ' , ' Thicker Than Water ' & More - TV By The Numbers by zap2it.com '' .
</item 3>

<item 4>
The Curse of Oak Island
Contents ( hide ) 1 Overview 1.1 Background 1.2 Theories 2 Series overview 3 Production 4 Episodes 4.1 Season 1 ( 2014 ) 4.2 Season 2 ( 2014 -- 2015 ) 4.3
Season 3 ( 2015 -- 2016 ) 4.4 Season 4 ( 2016 -- 2017 ) 4.5 Season 5 ( 2017 -- 2018 ) 5 References 6 Further reading 7 External links Overview ( edit ) The
Curse of Oak Island follows brothers Marty and Rick Lagina , originally from Kingsford , Michigan , through their efforts to find the speculated treasure or
historical artifacts believed to be on Oak Island . The series discusses the history of the island , recent discoveries , theories , and prior attempts to
investigate the site . Areas of interest include the `` Money Pit '' , Borehole 10 - x , Smith 's Cove , `` Nolan 's Cross '' , the `` Hatch '' , the ``
Watchtower '' and the `` Swamp '' .
</item 4>

<item 5>
The Curse of Oak Island
They find a tiny piece of metal . `` The Mystery of Smith 's Cove '' January 12 , 2014 ( 2014 - 01 - 12 ) 2.35 A scuba team that includes Marty 's son Alex
Lagina dives Smith 's Cove and finds what are claimed to be non-indigenous coconut fibres and anomalous stones . Meanwhile , more metal fragments and cat bones
are found in the slurry from 10 - X . `` Voices from the Grave '' January 19 , 2014 ( 2014 - 01 - 19 ) 2.33 As Rick and Marty Lagina begin working to drain a
swamp , they are visited by a woman who lost her father and brother to a tragic accident on Oak Island . `` The Secret of Solomon 's Temple '' January 26 , 2014
( 2014 - 01 - 26 ) 2.72 A visitor to the island presents Rick and Marty Lagina with his theory about where the treasure on Oak Island is located and the idea
that the Menorah might be among the treasures for which they are searching .
</item 5>

<item 6>
The Curse of Oak Island
The Curse of Oak Island - wikipedia The Curse of Oak Island Jump to : navigation , search The Curse of Oak Island Genre Reality Narrated by Robert Clotworthy
Country of origin Canada Original language ( s ) English No. of seasons 5 No. of episodes 62 Production Executive producer ( s ) Kevin Burns Camera setup
Multiple Running time 43 minutes Production company ( s ) Prometheus Entertainment Distributor A&E Networks Release Original network History Canada Original
release January 5 , 2014 ( 2014 - 01 - 05 ) -- present External links Website Production website The Curse of Oak Island is an active reality television series
that first premiered in Canada on the History network on January 5 , 2014 . The show features what is known as the Oak Island mystery , showing efforts to
search for historical artifacts and treasure .
</item 6>

<item 7>
The Curse of Oak Island
26 11 `` Sword Play '' January 19 , 2016 ( 2016 - 01 - 19 ) 2.82 The team has the Roman sword investigated and find that it is a modern reproduction . There is
an unproductive search for treasure north of the Money Pit . 27 12 `` Voices from Below '' January 26 , 2016 ( 2016 - 01 - 26 ) 3.17 The team dives to the
bottom of borehole 10X . In a separate investigation , a cavity is found far underground near the Money Pit . 28 13 `` Secrets and Revelations '' February 2 ,
2016 ( 2016 - 02 - 02 ) 3.41 The diving investigation of borehole 10X concludes with nothing found . Relatives of the original Oak Island treasure hunters
present a gold cross which is said to have come from the treasure . Season 4 ( 2016 -- 2017 ) ( edit ) No . overall No.
</item 7>

<item 8>
The Curse of Oak Island
The team wants to continue searching the swamp . The team proposes pumping borehole 10 - X dry to enable yet another round of searches . The team wants to
search more of the Island with metal detectors in the future . Note : This episode is a special . Season 5 ( 2017 -- 2018 ) ( edit ) No . overall No. in season
Title Original air date Viewers ( millions ) 45 `` Forever Family '' November 7 , 2017 ( 2017 - 11 - 07 ) 2.95 A diver is sent to the bottom of borehole C - 1 .
Mud is recovered . A nail is found in an old spoils pile from GAL - 1 . A copper coin is found in the woods near Issac 's Point . 46 `` Dead Man 's Chest ''
November 14 , 2017 ( 2017 - 11 - 14 ) 2.98 The sea chest of a captain who lived in Nova Scotia in the 1780s is examined . Salt water starts coming out the top
of borehole C - 1 . Another copper coin is found on the island .
</item 8>

<item 9>
The Curse of Oak Island
Reader 's Digest -- via readersdigest.ca . External links ( edit ) Official website Official Facebook Page The Curse of Oak Island on IMDb History original
programming Current Alone American Pickers American Restoration Ancient Aliens Counting Cars The Curse of Oak Island Forged in Fire Hunting Hitler Ice Road
Truckers Knightfall Mountain Men Ozzy & Jack 's World Detour Pawn Stars Six Swamp People Vikings Former 20th Century with Mike Wallace Appalachian Outlaws
Alaska Off - Road Warriors America Unearthed American Eats Ancient Discoveries Ancients Behaving Badly Around the World in 80 Ways Ax Men Barbarians Battle 360
° Battlefield Detectives Battles BC Big Easy Motors Big Rig Bounty Hunters Big Shrimpin ' Billion Dollar Wreck Boneyard Brad Meltzer 's Decoded Breaking Vegas
Cajun Pawn Stars Cities of the Underworld Civil War Combat Clash of the Gods The Conquerors Conquest The Crusades : Crescent and the Cross Decisive Battles
Declassified Decoding the Past Deep Sea Detectives Digging for the Truth Dogfights Down East Dickering Engineering an Empire Evolve Expedition Africa Extreme
Trains Food Tech Full Metal Jousting Gangland Gangland Undercover Great Minds with Dan Harmon Greatest Tank Battles God ,
</item 9>

<item 10>
The Curse of Oak Island
A visitor shows them alleged evidence that the treasures from King Solomon 's Temple could be buried on Oak Island . 8 `` The Eight - Pointed Star '' November
18 , 2014 ( 2014 - 11 - 18 ) 2.23 A treasure hunter presents a theory that Phoenicians visited the island 2500 years ago and left behind the ark of the covenant
. Rick and Marty Lagina unsuccessfully look for evidence to prove it while also trying to locate the original Money Pit . 9 `` The Breakthrough '' November 25 ,
2014 ( 2014 - 11 - 25 ) 2.15 A tree stump in the swamp is examined . Core samples extracted by drilling are discovered to contain rocks and wood . 10 5 `` The
90 - Foot Stone '' December 2 , 2014 ( 2014 - 12 - 02 ) 2.46 A visitor comes to the island suggesting that he has discovered a secret method of getting to the
treasure . He claims that Francis Bacon has left behind instructions to the effect that the `` flood tunnels '' can be disabled by pouring corn into the money
pit .
</item 10>

<item 11>
The Curse of Oak Island
2018 '' . Showbuzz Daily . Retrieved March 7 , 2018 . Further reading ( edit ) MacDonald , David ( 1965 ) . `` Treasure Hunt : The Mystery of Oak Island '' .
Reader 's Digest -- via readersdigest.ca .
</item 11>

<item 12>
The Curse of Oak Island
5 5 `` The Find '' February 9 , 2014 ( 2014 - 02 - 09 ) 2.97 The team digs in a shallow muddy swamp and finds what appears to be an antique Spanish copper coin
. A diver is later sent into the swamp and finds no additional objects . Season 2 ( 2014 -- 2015 ) ( edit ) No . overall No. in season Title Original air date
Viewers ( millions ) 6 `` Once In , Forever In '' November 4 , 2014 ( 2014 - 11 - 04 ) 2.60 After dating the Spanish coin they found last summer to 1652 ,
brothers Rick and Marty Lagina return to Oak Island and begin searching the swamp again . Two men perform a Nuclear Magnetic Resonance test in which they
present a map of ground voids and metals under the ground . 7 `` Return To The Money Pit '' November 11 , 2014 ( 2014 - 11 - 11 ) 2.15 The team drills in the
area of the money pit but is unable to drill through the underground material .
</item 12>

<item 13>
The Curse of Oak Island
overall No. in season Title Original air date Viewers ( millions ) 29 `` Going for Broke '' November 15 , 2016 ( 2016 - 11 - 15 ) 2.62 The team agrees to turn
focus over to the Money Pit and review what they have collected . Researcher Zena Halpern presents a handmade copy of what she claims is a French map from 1347
of Oak Island . The map shows locations for a `` hatch '' , a `` valve '' and an `` anchor '' on the Island . A theory is presented based on a purported
decoding of a cipher that Joab at the time of King David transported the Ark of the Covenant to North Africa from which it was later transported onward by the
Knights Templar from the then - Portuguese town of Safi in Morocco to Oak Island . 30 `` Always Forward '' November 22 , 2016 ( 2016 - 11 - 22 ) 2.66 While
preparing to excavate the Money Pit , the team investigates an 18th century well on mainland Nova Scotia .
</item 13>

<item 14>
The Curse of Oak Island
Lee Lamb and Richard Restall visit the island . Richard Restall is identified conclusively as the owner of the toy gun . 49 5 `` Bone Dry '' December 5 , 2017 (
2017 - 12 - 05 ) 3.16 An iron spike is found on the beach . Some small pottery fragments are brought up from one of the boreholes . Two human bone fragments
were recovered and sent in for testing . 50 6 `` Remains of the Day '' December 12 , 2017 ( 2017 - 12 - 12 ) 3.01 A piece of leather is found . Rick Lagina has
headaches and a rash . He is later diagnosed as having lyme disease . The team intends to have the previously discovered human bone fragments carbon dated . 51
7 `` The Lot Thickens '' December 19 , 2017 ( 2017 - 12 - 19 ) 3.13 A theory is presented that Sir Francis Drake is buried on Oak Island in a vault with gold
treasure . It is suggested that the lack of any records documenting Drake travelling to Canada is proof that he must have travelled to Canada .
</item 14>

<item 15>
The Curse of Oak Island
Note : This episode is a special . 59 15 `` Steel Trapped '' February 20 , 2018 ( 2018 - 02 - 20 ) 2.99 Independent researcher Kathleen McGowan Coppens offers
an unsupported theory that the lead cross was part of a necklace used by Templars to smuggle gold . She also claims that the country of Canada was named by the
Templars after the town of Sarlat - la - Canéda in France . A rusty keyhole plate is found in the woods . On examination , the exposed surface of the drilling
obstruction at the money pit appears to be rocks and clay soil . The borehole later fills with water . The team arranges for a diver to go down the borehole .
60 16 `` Seeing Red '' February 27 , 2018 ( 2018 - 02 - 27 ) 3.02 An excavation is done at Smith 's cove and wood is found . The team plans for further
excavations at Smith 's cove next year . A button claimed to be from the 1700s and an old jewelry fragment are located by metal detector .
</item 15>

<item 16>
The Curse of Oak Island
Series overview ( edit ) Season Episodes Originally aired First aired Last aired 5 January 5 , 2014 ( 2014 - 01 - 05 ) February 9 , 2014 ( 2014 - 02 - 09 ) 10
November 4 , 2014 ( 2014 - 11 - 04 ) January 13 , 2015 ( 2015 - 01 - 13 ) 13 November 10 , 2015 ( 2015 - 11 - 10 ) February 2 , 2016 ( 2016 - 02 - 02 ) 16
November 15 , 2016 ( 2016 - 11 - 15 ) February 21 , 2017 ( 2017 - 02 - 21 ) 5 18 November 7 , 2017 ( 2017 - 11 - 07 ) March 6 , 2018 ( 2018 - 03 - 06 )
Production ( edit ) Having started in 2014 , The Curse of Oak Island is currently in its fifth season . On August 2 , 2016 , it was announced that Nova Scotia
Business Inc.
</item 16>

<item 17>
The Curse of Oak Island
On August 2 , 2016 , it was announced that Nova Scotia Business Inc. approved $1,271,546 in film funding for the production of the 4th season . In October 2017
, a fifth season was announced , which began airing on November 7 , 2017 . Episodes ( edit ) Season 1 ( 2014 ) ( edit ) No . overall No. in season Title
Original air date Viewers ( millions ) `` What Lies Below '' January 5 , 2014 ( 2014 - 01 - 05 ) 2.53 Brothers Rick and Marty Lagina now own most of Oak Island
. Determined to resume the search for treasure on the island , they explore an abandoned shaft called Borehole 10 - X and use water pressure to pump material to
the surface . They find a tiny piece of metal .
</item 17>

<item 18>
The Curse of Oak Island
Background ( edit ) The Lagina brothers became fascinated with the island after reading the January 1965 issue of Reader 's Digest magazine that features an
article on the Restall family 's work to investigate the so - called `` Money Pit '' . Marty and his brother Rick obtained a controlling interest in Oak Island
Tours , which reportedly owns most of the island . The brothers were later approached by Prometheus Entertainment to do a reality show . Rick and Marty have
engaged the assistance of father - and - son Dan and Dave Blankenship , permanent residents of the island who have likewise been searching for treasure since
the 1960s . Theories ( edit ) The series explores various Oak Island theories and conjectures through conversations with independent researchers .
</item 18>

<item 19>
The Curse of Oak Island
Guns & Automobiles Great Lake Warriors Hairy Bikers Haunted History The History of Sex History 's Business History 's Lost & Found History 's Mysteries How the
Earth Was Made How the States Got Their Shapes Human Weapon Ice Pilots NWT Join or Die with Craig Ferguson Jurassic Fight Club Last Stand of the 300 Life After
People The Lost Evidence Lost in Transmission Lost Worlds MadHouse Mail Call Man , Moment , Machine Mega Disasters Mega Movers Military Blunders Modern Marvels
( episodes ) MonsterQuest Monumental Challenge The Most Mounted in Alaska MysteryQuest Nostradamus Effect Only in America with Larry the Cable Guy Patton 360 °
Pawnography Prehistoric Megastorms The Presidents Reel to Real Rome : Rise and Fall of an Empire Save Our History Shark Wranglers Shootout Shockwave Sliced The
States Stan Lee 's Superhumans Surviving History Tactical to Practical Tales of the Gun That 's Impossible Top Gear Top Guns Top Shot Tougher In Alaska UFO
Files UFO Hunters United Stats of America The Universe Warriors Weird U.S.
</item 19>

<item 20>
The Curse of Oak Island
Pieces of wood are carbon dated . The third excavation on the island this season reaches bedrock with nothing found . The team decides to dig another hole . 43
15 `` Blood is Thicker '' February 21 , 2017 ( 2017 - 02 - 21 ) 3.79 The final excavation of the season leads to the discovery of scrap metal pieces , a washer
, several hex nuts and a button . Season finale featured McGinnis gold cross , iron spike , and other artifacts evaluated by antiques appraiser Dr. Lori
Verderame ( Ph. D. - History of Art and Architecture ) . Note : This episode aired as a 2 - hour special . 44 16 `` Drilling Down '' February 28 , 2017 ( 2017 -
02 - 28 ) 1.72 The team is interviewed at the end of season . The wood from borehole 10 - X is carbon dated as being from 1670 - 1780 . A new cipher is decoded
leading the team to once again believe that there is a `` hatch '' somewhere on the island .
</item 20>
=== END ITEM id=05779c90306fc12b ===

=== ITEM id=25d3901cb157286e ===
Gold sentences and facts:
Sentence 0:  The album was Prince's third to be released that year (along with "Chaos and Disorder" and the soundtrack album of the Spike Lee movie "Girl 6"), which made 1996 one of the most prolific years for material released by Prince.
  Fact 0.0: The album was Prince's third album released in 1996.
  Fact 0.1: One of Prince's other 1996 releases was "Chaos and Disorder".
  Fact 0.2: One of Prince's other 1996 releases was the soundtrack album of the Spike Lee movie "Girl 6".
  Fact 0.3: 1996 was one of the most prolific years for material released by Prince.
Sentence 1:  His production company, 40 Acres and a Mule Filmworks, has produced over 35 films since 1983.
  Fact 1.0: Prince's production company is 40 Acres and a Mule Filmworks.
  Fact 1.1: 40 Acres and a Mule Filmworks has produced over 35 films since 1983.

Retrieved items:
<item 1>
Dirty Girl (2010 film)
Dirty Girl is a 2010 American coming of age comedy-drama film written and directed by Abe Sylvia.

 It stars Juno Temple, Milla Jovovich and William H. Macy.

 It premiered at the 2010 Toronto International Film Festival on September 12, 2010.

 It was distributed theatrically by The Weinstein Company on October 7, 2011.
</item 1>

<item 2>
The Human Centipede 2 (Full Sequence)
The Human Centipede 2 (Full Sequence) is a 2011 Dutch black and white exploitation-horror film written, directed, and co-produced by Dutch filmmaker Tom Six.

 The sequel to Six's 2009 film "The Human Centipede (First Sequence)", the film stars Laurence R. Harvey as a mentally impaired English man who watches and
becomes obsessed with the first "Human Centipede" film, and decides to make his own "centipede" consisting of twelve people, including Ashlynn Yennie, an
actress from the first film.
</item 2>

<item 3>
Paul Schrader
Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.

 Schrader wrote or co-wrote screenplays for four Martin Scorsese films: "Taxi Driver" (1976), "Raging Bull" (1980), "The Last Temptation of Christ" (1988), and
"Bringing Out the Dead" (1999).

 Schrader has also directed 18 feature films, including his directing debut crime drama, "Blue Collar" (co-written with his brother, Leonard Schrader), the
crime drama "Hardcore" (a loosely autobiographical film also written by Schrader), his 1982 remake of the horror classic "Cat People", the crime drama "American
Gigolo" (1980), the biographical drama "" (1985), the cult film "Light Sleeper" (1992), the drama "Affliction" (1997), the biographical film "Auto Focus"
(2002), and the erotic dramatic thriller "The Canyons" (2013).
</item 3>

<item 4>
Dan Ouellette
Giger and Beksinski, and he has been featured in magazines internationally.

 David Bowie commented while looking at Dan's art that he has noticed a strong influence of science fiction on contemporary art.

 Giger saw a different aspect, saying simply "Very bony."

 He grew to adore the cinema of Fellini and later to marvel at Lynch's "Eraserhead".

 Rather than pursue a formal education in the fine arts he chose to study the craft of film making and after college he became a production designer working on
feature films in New York City starting with his work as a production designer for Hal Hartley in 1990 with Trust and then, in 1992, with Simple Men.
</item 4>

<item 5>
Mary Sweeney
Mary Sweeney is an American film producer, director, writer and film editor, who collaborated for 20 years with her husband, avant-garde American film director,
David Lynch.

 Sweeney worked with Lynch on several films and television series, most notably the original "Twin Peaks" series (1990), "Lost Highway" (1997), "The Straight
Story", (1999) and "Mulholland Drive" (2001).

 Sweeney is the Dino and Martha De Laurentiis Endowed Professor in the Writing Division of the School of Cinematic Arts at the University of Southern
California.

 She is the Chair of the Film Independent Board of Directors.
</item 5>

<item 6>
Mark Lee Ping-bing
Mark Lee Ping-bing (李屏賓; born August 8, 1954) is a Taiwanese cinematographer, photographer and author with over 70 films and 21 international awards to his
credit including 2 Glory Of The Country Awards from the Government Information Office of Taiwan and the president of Taiwan's Light Of The Cinema Award.

 Lee began his film career in 1977 and in 1985 he started his prolific collaboration with Taiwanese filmmaker Hou Hsiao-hsien.

 Known best for his use of natural lighting utilizing real film and graceful camera movement, Lee received the Grand Technical Prize at the Cannes Film Festival
in 2000 for "In the Mood for Love".

 A member of the Academy of Motion Picture Arts and Sciences, Lee was honored with nominations by the American Society of Cinematographers for its 2014 First
Annual Spotlight Award for Best Cinematography for his work on the 2012 film "Renoir" and by the French Academy of Cinema Arts for a Cesar Award for Best
Cinematography in 2014 also for the film "Renoir".
</item 6>

<item 7>
Mel Gibson filmography
Mel Gibson, AO, is an American actor, director, producer and screenwriter who made his acting debut on the Australian television drama series "The Sullivans"
(1976– 1983).

 While a student at the National Institute of Dramatic Art in Sydney, he was given an uncredited role in "I Never Promised You a Rose Garden" and subsequently
appeared as a leading actor in the micro budget surf drama "Summer City" (both in 1977).

 Gibson rose to prominence during the Australian New Wave cinema movement in the early 1980s, having appeared in his breakthrough role in George Miller's
dystopian action film "Mad Max" (1979), portraying the eponymous hero.

 He reprised the role in its sequels, "Mad Max 2" (1981) and "Mad Max Beyond Thunderdome" (1985).

 He appeared in Peter Weir's war drama "Gallipoli" (1981) and the romantic drama "The Year of Living Dangerously" (1982).
</item 7>

<item 8>
Cher filmography
Throughout her acting career, Cher has mainly in comedy, drama, and romance films.

 She has appeared in thirteen films, including two as a cameo.

 She has also appeared in one starring theater role, numerous television commercials and directed a piece of the motion picture "If These Walls Could Talk" in
1996 and some of her music videos of the Geffen-era in late 1980s and in early 1990s.

 Cher has starred in various international television commercials, as well as high-profile print advertising for Lori Davis (1992).

 Before she started her film career, she had a couple of hits in the 1960s, as a solo artist, and with her ex-husband Sonny Bono as the couple Sonny & Cher.
</item 8>

<item 9>
The Doom Generation
The Doom Generation is a 1995 American dark comedy film written and directed by Gregg Araki.

 It stars James Duval, Rose McGowan, and Johnathon Schaech.

 The film follows two troubled teenage lovers Amy Blue (McGowan) and Jordan White (Duval) who pick up a young handsome drifter named Xavier Red (Schaech).

 After he accidentally kills a store's clerk, the trio embarks on a journey full of sex, violence, and people from Amy's past.

 Billed as "A Heterosexual Movie by Gregg Araki", "The Doom Generation" is the second film in the director's trilogy known as the "Teenage Apocalypse Trilogy",
the first being "Totally Fucked Up" (1993) and the last one "Nowhere" (1997).

 The characters of Amy Blue and Jordan White are based on the Mark Beyer comic strip "Amy and Jordan".
</item 9>

<item 10>
The Sasquatch Gang
The Sasquatch Gang (also known as The Sasquatch Dumpling Gang) is a 2006 comedy film written and directed by Tim Skousen, the first assistant director on
"Napoleon Dynamite".
</item 10>

<item 11>
List of accolades received by The Sixth Sense
"The Sixth Sense" is an American supernatural thriller film, written and directed by M. Night Shyamalan.

 The film was released on August 6, 1999, grossing over $26,600,000 on its opening weekend and ranking first place at the box office.

 Overall the film grossed over $293,500,000 domestically and $672,800,000 worldwide, which is approximately 16.8 times its budget of $40 million.

 "The Sixth Sense" was well received by critics, with an approval rating of 85% from review aggregator Rotten Tomatoes.
</item 11>

<item 12>
Chris Gorak
Chris Gorak is an American film director who started as an art director and production designer.

 He directed the 2006 film "Right at Your Door" and the 2011 film "The Darkest Hour".

 Gorak began working in the film industry in the 1990s as an art director.

 In the 2000s, he worked on several films as production designer before becoming a film director.
</item 12>

<item 13>
Cannibal boom
Only four other cannibal films were made after 1981 until the fad's conclusion in 1988 with Antonio Climati's "Natura Contro".
</item 13>

<item 14>
Still Kicking (film)
Still Kicking: Six Artistic Women of Project Arts & Longevity is a 2006 32-minute documentary film by Pacific Grove filmmaker Greg Young, featuring six Bay Area
women role models over 85 years old who remained artistically active.

 The catalyst for Young's film was Amy Gorman and Frances Kandl's Project Arts & Longevity through which they were exploring the link between longevity and
artistic vitality.

 Along with the film the joint project resulted in a book entitled Aging Artfully.
</item 14>

<item 15>
Shajoon Kariyal
He debuted as a director with "Rajaputhran" (1996), starring Suresh Gopi, Shobhana and Vikram.

 He has directed many films, including the commercially successful "Thachiledathu Chundan" (1999) and the critically acclaimed "Vadakkumnadhan" (2006).

 After "Vadakkumnadhan", he planned two films, "Raman Police" and "Talkies", but both the projects did not work out.

 In 2012, he directed "Chettayees" which he also co-produced, as one of the five partners of the newly launched production house Thakkaali Films.

 His latest film is "Sir C. P." (2015).
</item 15>

<item 16>
Atom Egoyan
Atom Egoyan, {'1': ", '2': ", '3': ", '4': "} (born July 19, 1960) is a Canadian stage and film director, writer and producer.

 Egoyan made his career breakthrough with "Exotica" (1994), a film set primarily in and around the fictional Exotica strip club.

 Egoyan's most critically acclaimed film is the drama "The Sweet Hereafter" (1997), for which he received two Academy Award nominations, and his biggest
commercial success is the erotic thriller "Chloe" (2009).
</item 16>

<item 17>
Girl 6
Girl 6 is a 1996 American comedy-drama film by director Spike Lee about a phone sex operator.

 Theresa Randle played the title character, and playwright Suzan-Lori Parks wrote the screenplay.

 The soundtrack is composed entirely of songs written by Prince.

 The film was screened in the Un Certain Regard section at the 1996 Cannes Film Festival.

 Directors Quentin Tarantino and Ron Silver make cameo appearances as film directors at a pair of interesting auditions.

 It is the first film directed by Lee in which he did not write the screenplay.
</item 17>

<item 18>
Six Cylinder Love
Six Cylinder Love is a lost 1923 silent film comedy produced and distributed by Fox Film and directed by Elmer Clifton.

 It is based on a popular 1921 Broadway play and stars Ernest Truex from the play.

 Also appearing in the film from the Broadway play were Donald Meek and Ralph Sipperly.
</item 18>

<item 19>
Spike Lee
Shelton Jackson "Spike" Lee (born March 20, 1957) is an American film director, producer, writer, and actor.

 His production company, 40 Acres and a Mule Filmworks, has produced over 35 films since 1983.
</item 19>

<item 20>
Pamela B. Green
Pamela B. Green is an American film producer and director known for her work in feature film titles and motion graphics.

 She is the director and producer of the documentary "Be Natural: The Untold Story of Alice Guy-Blache".
</item 20>
=== END ITEM id=25d3901cb157286e ===
