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

=== ITEM id=8aa22095670c92b4 ===
Gold sentences and facts:
Sentence 0: Large denominations of United States currency greater than $100 were circulated by the United States Treasury until 1969 . Since then , U.S. dollar banknotes have only been issued in seven denominations : $1 , $2 , $5 , $10 , $20 , $50 , and $100 .
  Fact 0.0: Large denominations of United States currency greater than $100 were circulated by the United States Treasury until 1969.
  Fact 0.1: Since 1969, U.S. dollar banknotes have only been issued in seven denominations.
  Fact 0.2: The seven denominations of U.S. dollar banknotes issued since 1969 are $1, $2, $5, $10, $20, $50, and $100.

Retrieved items:
<item 1>
Large denominations of United States currency
1216a Lincoln - Abraham Abraham Lincoln ( Charles Burt ) 000500 $500 FRN 1928 -- 34 Fr. 2200g McKinley - William William McKinley ( John Eissler ) 000500 $500
GC 1928 Fr. 2407 McKinley - William William McKinley ( John Eissler ) 001000 $1,000 LT 1862 -- 63 Fr. 186e Morris - Robert Robert Morris ( Charles Schlecht )
Unique ( variety ) 5 known ( type ) 001000 $1,000 LT 1869 Fr. 186f Proof Clinton - DeWitt DeWitt Clinton 2 known 001000 $1,000 LT 1878 Fr. 187a Clinton - DeWitt
DeWitt Clinton Columbus in his study ( Henry Gugler ) 001000 $1,000 LT 1880 Fr. 187k Clinton - DeWitt DeWitt Clinton Columbus in his study ( Henry Gugler ) 4
known ( variety ) ~ 20 -- 25 known ( type ) 001000 $1,000 IBN 1863 Fr.
</item 1>

<item 2>
Large denominations of United States currency
Large denominations of United States currency - wikipedia Large denominations of United States currency Jump to : navigation , search This article needs
additional citations for verification . Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and
removed . ( February 2016 ) ( Learn how and when to remove this template message ) Large denominations of United States currency greater than $100 were
circulated by the United States Treasury until 1969 . Since then , U.S. dollar banknotes have only been issued in seven denominations : $1 , $2 , $5 , $10 , $20
, $50 , and $100 . Contents ( hide ) 1 Overview and history 2 Public versus institutional use 3 Passive retirement 4 In popular culture 5 High - denomination (
HD ) banknote issuing data 6 High - denomination United States banknotes 7 See also 8 References 8.1 Footnotes 8.2 Notes 8.3 Bibliography 9 External links
Overview and history ( edit ) Large - denomination currency ( i.e.
</item 2>

<item 3>
United States two-dollar bill
Reason.com . Retrieved June 15 , 2017 . Jump up ^ `` Lunchroom Lunacy : ISD cops investigate $2 bill spent on school lunch '' . abc13.com . Retrieved Feb 27 ,
2018 . Jump up ^ `` Series 1995 $2 '' . USpapermoney.info . Retrieved February 9 , 2011 . Jump up ^ `` Series 2003 $2 '' . USpapermoney.info . Retrieved
February 9 , 2011 . Jump up ^ `` BEP to Raise Uncut Currency Sheet Prices '' . coinnews.net . Retrieved July 21 , 2012 . Jump up ^ `` Large Size. 1896 . Silver
Certificates . Bound Presentation Set of the First Educational Uncut Sheets. $1 , $2 , and $5 . Fr - 224 , 247 , and 268 . PMG Photo Proof Certificates '' .
stacksbowers.com . Retrieved July 21 , 2012 . Jump up ^ `` Woz and the Secret Service : `` The infamous $2 bill incident '' `` .
</item 3>

<item 4>
United States two-dollar bill
Visual snapshot ( edit ) A chronological display of the American two - dollar bill . Visual collection of the two - dollar bill throughout the history of the
United States . Usage ( edit ) Over five million $2 bills are entered into the database of the American currency - tracking website Where 's George ? . Because
$2 bills are uncommon in daily use , their use can make a particular group of spenders visible . A documented case of using two - dollar bills to send a message
to a community is the case of Geneva Steel and the communities in surrounding Utah County . In 1989 , Geneva Steel paid its employee bonuses in $2 bills . When
the bills began to appear in different places , people recognized the importance of the company to the local economy . Use of the two - dollar bill is also
being suggested by some gun rights activists to show support for Second Amendment rights , particularly at stores that allow Open Carry or Concealed carry of
weapons on their premises . Two - dollar notes have also seen increased usage in situations where tipping is encouraged , especially in strip clubs .
</item 4>

<item 5>
Large denominations of United States currency
dollar U.S. Mint Philadelphia San Francisco Denver West Point Bureau of Engraving and Printing Mutilated currency Current coinage Penny ( 1 ¢ ) Nickel ( 5 ¢ )
Dime ( 10 ¢ ) Quarter ( 25 ¢ ) Half dollar ( 50 ¢ ) Dollar ( $1 ) Bullion coinage America the Beautiful Silver Bullion Coins American Buffalo American Gold
Eagle American Platinum Eagle American Silver Eagle American Palladium Eagle Current paper money $1 $2 $5 $10 $20 $50 $100 See also Bicentennial coinage
Commemoratives Early Commemoratives Modern Commemoratives Confederate dollar Large denominations Obsolete denominations Promotional fake denominations
Counterfeit United States currency Mill Coin production In God We Trust E pluribus unum Annuit cœptis Nicknames Replacement banknote Sales tax token ( hide )
Obsolete United States currency and coinage Topics United States coinage United States dollar History of the United States dollar Coins Half cent ( 1793 -- 1857
) Fugio Cent ( 1787 ) Large cent ( 1793 -- 1857 ;
</item 5>

<item 6>
Large denominations of United States currency
379c Meade - George George Meade ( Charles Burt ) 2 known ( variety ) 3 known ( type ) 001000 $1,000 NBN 1865 -- 75 Fr. 465 Proof zScott - Winfield - Washington
- George Scott entering City of Mexico ( left ) ( Alfred Jones ) United States Capitol ( right ) ( James Smillie ) Washington resigning his commission ( rev ) (
Frederick Girsch ) Unknown 001000 $1,000 FRN 1918 Fr. 1133d Hamilton - Alexander Alexander Hamilton ( G.F.C. Smillie ) Eagle ( rev ) ( Marcus W. Baldwin )
001000 $1,000 GC 1863 Fr. 1166e Proof zEagle - shield - Justice - scales Eagle with shield or E Pluribus Unum ( Charles Skinner ) Justice with scales Unique
001000 $1,000 GC 1870 -- 75 Fr. 1166o Proof Hamilton - Alexander Alexander Hamilton ( Charles Burt ) Unique 001000 $1,000 GC 1882 Fr. 1218g Hamilton - Alexander
Alexander Hamilton ( G.F.C.
</item 6>

<item 7>
Large denominations of United States currency
The display has since been dismantled and the bills sold to private collectors . Jump up ^ The following types of United States banknotes were not issued in
high denominations and are not included in the list below : Demand notes , Federal Reserve bank notes ( large or small size ) , legal tender ( small size ) ,
silver certificates ( small size ) , National Bank Notes ( small size ) The table sections are sorted by their appearance in the Friedberg reference book . Jump
up ^ Large size notes represent the earlier types or series of U.S. banknotes . Their `` average '' dimension is ​ 7 ⁄ × ​ 3 ⁄ inches ( 187 × 79 mm ) . Small
size notes ( described as such due to their size relative to the earlier large size notes ) are an `` average '' ​ 6 ⁄ × ​ 2 ⁄ ( 156 × 67 mm ) , the size of
modern U.S. currency . `` Each measurement is ± 0.08 inches ( 2 mm ) to account for margins and cutting '' .
</item 7>

<item 8>
Large denominations of United States currency
1915 ) Patterns Two - cent billon ( 1836 ) Three - cent bronze ( 1863 ) Stella ( 1879 -- 1880 ) Currency Discontinued denominations Fractional currency Large
denominations of currency Discontinued currency types Early American currency Compound interest treasury note Demand Note Federal Reserve Bank Note Gold
certificate Interest bearing note National Bank Note National gold bank note Refunding Certificate Silver certificate Treasury or Coin Note Treasury Note ( 19th
century ) United States Note United States postal notes Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Large_denominations_of_United_States_currency&oldid=834172209 '' Categories : Paper money of the United States Hidden
categories : Articles needing additional references from February 2016 All articles needing additional references Articles containing potentially dated
statements from May 2009 All articles containing potentially dated statements Use mdy dates from November 2012 Talk Contents About Wikipedia فارسی Polski Tiếng
Việt 中文 Edit links This page was last edited on 4 April 2018 , at 09 : 16 . Text is available under the Creative Commons Attribution - ShareAlike License ;
additional terms may apply .
</item 8>

<item 9>
United States two-dollar bill
dollar U.S. Mint Philadelphia San Francisco Denver West Point Bureau of Engraving and Printing Mutilated currency Current coinage Penny ( 1 ¢ ) Nickel ( 5 ¢ )
Dime ( 10 ¢ ) Quarter ( 25 ¢ ) Half dollar ( 50 ¢ ) Dollar ( $1 ) Bullion coinage America the Beautiful Silver Bullion Coins American Buffalo American Gold
Eagle American Platinum Eagle American Silver Eagle American Palladium Eagle Current paper money $1 $2 $5 $10 $20 $50 $100 See also Bicentennial coinage
Commemoratives Early Commemoratives Modern Commemoratives Confederate dollar Large denominations Obsolete denominations Promotional fake denominations
Counterfeit United States currency Mill Coin production In God We Trust E pluribus unum Annuit cœptis Nicknames Replacement banknote Sales tax token Retrieved
from `` https://en.wikipedia.org/w/index.
</item 9>

<item 10>
Large denominations of United States currency
2230b Chase - Salmon Salmon P. Chase 010000 $10,000 GC 1928 Fr. 2411 Chase - Salmon Salmon P. Chase 010000 $10,000 GC 1934 Fr. 2412 Chase - Salmon Salmon P.
Chase 100000 $100,000 GC 1934 Fr. 2413 Wilson - Woodrow Woodrow Wilson ( G.F.C. Smillie ) Reverse ( Frederick Pauling ) See also ( edit ) Numismatics portal
Currency of the United States Gold certificate Fake denominations Silver certificate ( United States ) Silver standard Treasury Note ( 1890 -- 91 ) References (
edit ) Footnotes ( edit ) Jump up ^ One hundred $10,000 bills were on display for many years by Benny Binion at Binion 's Horseshoe casino in Las Vegas , Nevada
, where they were encased in acrylic . The display has since been dismantled and the bills sold to private collectors .
</item 10>

<item 11>
Large denominations of United States currency
326 . Jump up ^ Newman , 2008 , p. 454 . Jump up ^ Newman , 2008 , p. 455 . Jump up ^ Friedberg & Friedberg , 2013 , p. 32 . Jump up ^ Fricke , 2014 , p. 122 &
124 . Jump up ^ United States Congress . Act of July , 17 1861 Chapter V. Washington D.C. : 1861 Jump up ^ `` Large denominations '' . Bureau of Engraving and
Printing / Treasury Website . Archived from the original on June 25 , 2014 . Retrieved June 20 , 2014 . Jump up ^ Palmer , Brian ( July 24 , 2009 ) . ``
Somebody Call Officer Crumb ! : How much cash can a corrupt politician cram into a cereal box ? '' . Slate.com . Retrieved July 24 , 2012 . As to `` cereal
boxes '' as a repository for ill - gotten bribes compare `` Little Tin Box '' in the musical Fiorello ! .
</item 11>

<item 12>
Large denominations of United States currency
In popular culture ( edit ) Before they were ' retired ' , host Monty Hall regularly tempted or teased contestants on Let 's Make a Deal with a $1,000 bill
featuring Grover Cleveland . High - denomination ( HD ) banknote issuing data ( edit ) Key to high denomination banknote type abbreviations Abbr Type Size
Series dates High denomination series date Comments $500 $1,000 $5,000 $10,000 $100,000 LT Legal tender Large 1862 -- 1923 1862 1863 1869 1874 1875 1878 1880
1862 1863 1869 1878 1880 1878 1878 -- CITN Compound interest treasury note Exception 1863 -- 1864 1863 1864 1864 -- -- -- IBN Interest bearing note Exception
1861 -- 1865 1861 1863 1864 1865 1861 1863 1864 1865 1861 1863 1864 1865 -- -- SC Silver certificate Large 1878 -- 1923 1878 1880 1878 1880
</item 12>

<item 13>
Large denominations of United States currency
currency were issued in high - denomination notes across nearly 20 different series dates . The obverse of United States banknotes generally depict either
historical figures , allegorical figures symbolizing significant concepts ( e.g. , liberty , justice ) , or a combination of both . The reverse designs range
from abstract scroll - work with ornate denomination identifiers to reproductions of historical art works . Public versus institutional use ( edit ) Series 1934
gold certificates ( $100 , $1,000 , $10,000 and $100,000 ) were issued after the gold standard was repealed and gold was compulsorily confiscated by order of
President Franklin Roosevelt on March 9 , 1933 ( see United States Executive Order 6102 ) . Thus the series 1934 notes were used only for intragovernmental (
i.e. , Federal Reserve Bank ) transactions and were not issued to the public . This series was discontinued in 1940 . The series 1928 gold certificate reverse
was printed in black and green . See history of the United States dollar .
</item 13>

<item 14>
Large denominations of United States currency
This was especially true for gold certificates from 1865 to 1934 . However , for the most part , the introduction of an electronic money system has made large -
scale cash transactions obsolete . When combined with concerns about counterfeiting and the use of cash in unlawful activities such as the illegal drug trade
and money laundering , it is unlikely that the U.S. government will re-issue large denomination currency in the near future , despite the amount of inflation
that has occurred since 1969 ( a $500 bill is now worth less , in real terms , than a $100 bill was worth in 1969 ) . According to the U.S. Department of
Treasury website , `` The present denominations of our currency in production are $1 , $2 , $5 , $10 , $20 , $50 and $100 . The purpose of the United States
currency system is to serve the needs of the public and these denominations meet that goal . Neither the Department of the Treasury nor the Federal Reserve
System has any plans to change the denominations in use today . ''
</item 14>

<item 15>
United States two-dollar bill
Some campaigns encourage people to participate in a hunt for the bills in order to win prizes . History ( edit ) Large - sized notes ( edit ) First $2 bill
issued in 1862 as a Legal Tender Note . Series 1886 $2 Silver Certificate depicting Winfield Scott Hancock Series 1890 featuring James McPherson . This `` Coin
Note '' was used for government purchases of silver bullion from the mining industry . ( approximately 7.4218 × 3.125 in ≅ 189 × 79 mm ) In March 1862 , the
first $2 bill was issued as a Legal Tender Note ( United States Note ) with a portrait of Alexander Hamilton ; the portrait of Hamilton used was a profile view
and is not the same portrait used currently for the $10 bill . The continental congress based on defending the United States , released on June 25 , 1776 ,
began to authorize $2 credit , the circulation of 49,000 copies . Pass two - dollar bill was first used in March 1862 . Between 1966 and 1976 , two - dollar
notes were not printed .
</item 15>

<item 16>
United States two-dollar bill
Small size ( edit ) The first small - size $2 Legal Tender Note printed ( Smithsonian ) Type Series Treasurer Secretary Seal Legal Tender Note 1928 , 1928 - A
to G Tate , Woods , Julian , Clark Mellon , Mills , Morgenthau , Vinson , Snyder Red Legal Tender Note 1953 , 1953 - A to C Priest , Smith , Granahan Humphrey ,
Anderson , Dillon Red Legal Tender Note 1963 , 1963 - A Kathryn E. Granahan Dillon & Fowler Red Federal Reserve Note 1976 Francine I. Neff William E. Simon
Green Federal Reserve Note 1995 Mary Ellen Withrow Robert E. Rubin Green Federal Reserve Note 2003 Rosario Marin John W. Snow Green Federal Reserve Note 2003 -
A Anna Escobedo Cabral John W. Snow Green Federal Reserve Note 2009 Rosa Gumataotao Rios Timothy F. Geithner Green Federal Reserve Note 2013 Rosa Gumataotao
Rios Jack Lew Green ^ α These are sourced by The Official Red Book ( Whitman ) . Visual snapshot ( edit ) A chronological display of the American two - dollar
bill .
</item 16>

<item 17>
Large denominations of United States currency
345c Sumner - Charles Charles Sumner ( Charles Burt ) 5 known ( variety ) 7 known ( type ) 000500 $500 TN 1891 Fr. 379 Proof Sherman - William William Tecumseh
Sherman None issued 000500 $500 NBN 1865 -- 75 Fr. 464 zCivilization - Sirius - Burgoyne Civilization ( left ) ( James D. Smillie ) Sirius arriving in New York
( right ) Surrender of General Burgoyne ( rev ) ( Frederick Girsch ) 2 known ( variety ) 3 known ( type ) 000500 $500 FRN 1918 Fr. 1132d Marshall - John John
Marshall ( Charles Schlecht ) de Soto discovering the Mississippi ( rev ) ( Frederick Girsch ) 000500 $500 GC 1863 Fr. 1166d Proof zEagle - shield Eagle with
shield or E Pluribus Unum ( Charles Skinner ) Unknown 000500 $500 GC 1870 -- 75 Fr. 1166i Lincoln - Abraham Abraham Lincoln ( Charles Burt ) Unique 000500 $500
GC 1882 -- 1922 Fr.
</item 17>

<item 18>
Large denominations of United States currency
See history of the United States dollar . Passive retirement ( edit ) Although they are still legal tender in the United States , high - denomination bills were
last printed on December 27 , 1945 , and officially discontinued on July 14 , 1969 , by the Federal Reserve System , due to ' lack of use ' . The $5,000 and
$10,000 effectively disappeared well before then . The Federal Reserve began taking high - denomination currency out of circulation ( destroying large bills
received by banks ) in 1969 . As of May 30 , 2009 , only 336 $10,000 bills were known to exist ; 342 remaining $5,000 bills ; and 165,372 remaining $1,000 bills
. Due to their rarity , collectors often pay considerably more than the face value of the bills to acquire them . Some are in museums in other parts of the
world . For the most part , these bills were used by banks and the Federal government for large financial transactions . This was especially true for gold
certificates from 1865 to 1934 .
</item 18>

<item 19>
Large denominations of United States currency
( 1995 ) . United States Large Size National Bank Notes . Society of Paper Money Collectors , Inc . ISBN 0 - 9648774 - 1 - 4 . Newman , Eric P. ( 2008 ) . The
Early Paper Money of America ( 5 ed . ) . Krause Publications . ISBN 0 - 89689 - 326 - X . Schwartz , John ; Lindquist , Scott ( 2011 ) . Standard Guide to
Small - Size U.S. Paper Money -- 1928 to Date . Krause Publications . ISBN 978 - 1 - 4402 - 1703 - 6 . Retrieved 14 February 2014 . External links ( edit )
Media related to Money of the United States by denomination at Wikimedia Commons Large Denominations from the Bureau of Engraving and Printing U.S. Department
of the Treasury United States currency and coinage Topics Federal Reserve System Federal Reserve Note U.S. dollar U.S.
</item 19>

<item 20>
Large denominations of United States currency
1218g Hamilton - Alexander Alexander Hamilton ( G.F.C. Smillie ) 001000 $1,000 GC 1907 -- 22 Fr. 1219 Hamilton - Alexander Alexander Hamilton 001000 $1,000 FRN
1928 -- 34 Fr. 2210g Cleveland - Grover Grover Cleveland ( John Eissler ) 001000 $1,000 GC 1928 Fr. 2408 Cleveland - Grover Grover Cleveland ( John Eissler )
001000 $1,000 GC 1934 Fr. 2409 Cleveland - Grover Grover Cleveland ( John Eissler ) 005000 $5,000 LT 1878 Fr. 188 Proof Madison - James James Madison ( Alfred
Sealey ) Eagle ( William Chorlton ) All notes have been redeemed , none outstanding 005000 $5,000 IBN 1863 Fr. 202 Proof zAltar - of - Liberty The Altar of
Liberty ( Louis Delnoce ) Unknown 005000 $5,000 IBN 1865 Fr.
</item 20>
=== END ITEM id=8aa22095670c92b4 ===

=== ITEM id=3120934412b1f7b9 ===
Gold sentences and facts:
Sentence 0: The American entry into World War I came in April 1917 , after more than two and a half years of efforts by President Woodrow Wilson to keep the United States out of the war . Apart from an Anglophile element urging early support for the British , American public opinion reflected that of the president : the sentiment for neutrality was particularly strong among Irish Americans , German Americans and Scandinavian Americans , as well as among church leaders and among women in general . On the other hand , even before World War I had broken out , American opinion had been more negative toward Germany than towards any other country in Europe . Over time , especially after reports of atrocities in Belgium in 1914 and following the sinking of the passenger liner RMS Lusitania in 1915 , the American people increasingly came to see Germany as the aggressor in Europe .
  Fact 0.0: The American entry into World War I came in April 1917.
  Fact 0.1: The American entry into World War I came after more than two and a half years of efforts by President Woodrow Wilson to keep the United States out of the war.
  Fact 0.2: Apart from an Anglophile element urging early support for the British, American public opinion reflected that of the president.
  Fact 0.3: The sentiment for neutrality was particularly strong among Irish Americans.
  Fact 0.4: The sentiment for neutrality was particularly strong among German Americans.
  Fact 0.5: The sentiment for neutrality was particularly strong among Scandinavian Americans.
  Fact 0.6: The sentiment for neutrality was particularly strong among church leaders.
  Fact 0.7: The sentiment for neutrality was particularly strong among women in general.
  Fact 0.8: Before World War I had broken out, American opinion had been more negative toward Germany than toward any other country in Europe.
  Fact 0.9: Over time, the American people increasingly came to see Germany as the aggressor in Europe.
  Fact 0.10: The shift toward seeing Germany as the aggressor was especially driven by reports of atrocities in Belgium in 1914.
  Fact 0.11: The shift toward seeing Germany as the aggressor was especially driven by the sinking of the passenger liner RMS Lusitania in 1915.

Retrieved items:
<item 1>
American entry into World War I
See also ( edit ) World War I portal Causes of World War I Diplomatic history of World War I United States in World War I United States home front during World
War I Footnotes ( edit ) Jump up ^ Jeanette Keith ( 2004 ) . Rich Man 's War , Poor Man 's Fight : Race , Class , and Power in the Rural South during the First
World War . U. of North Carolina Press . pp. 1 -- 5 . ISBN 978 - 0 - 8078 - 7589 - 6 . Jump up ^ Barnes , Harry Elmer . The Genesis of the World War ( 1925 )
pp. 590 -- 591 Jump up ^ `` World War One '' . BBC History . Jump up ^ Link , Arthur S. ( 1972 ) . Woodrow Wilson and the Progressive Era , 1910 -- 1917 . New
York : Harper & Row . pp. 252 -- 282 . ^ Jump up to : H.J. Res.
</item 1>

<item 2>
American entry into World War I
However , they overestimated how many ships they could sink and thus the extent Britain would be weakened . Finally , they did not foresee that convoys could
and would be used to defeat their efforts . They believed that the United States was so weak militarily that it could not be a factor on the Western Front for
more than a year . The civilian government in Berlin objected , but the Kaiser sided with his military . Business considerations ( edit ) The beginning of war
in Europe coincided with the end of the Recession of 1913 -- 1914 in America . Exports to belligerent nations rose rapidly over the first four years of the War
from $824.8 million in 1913 to $2.25 billion in 1917 . Loans from American financial institutions to the Allied nations in Europe also increased dramatically
over the same period . Economic activity towards the end of this period boomed as government resources aided the production of the private sector . Between 1914
and 1917 , industrial production increased 32 % and GNP increased by almost 20 % . The improvements to industrial production in the United States outlasted the
war .
</item 2>

<item 3>
American entry into World War I
Bourne believes elites knew full well what going to war would entail and the price in American lives it would cost . If American elites could portray the United
States ' role in the war as noble , they could convince the generally isolationist American public war would be acceptable . Above all , American attitudes
towards Germany focused on the U-boats ( submarines ) , which sank the Lusitania in 1915 and other passenger ships `` without warning '' . That appeared to
Americans as an unacceptable challenge to America 's rights as a neutral country , and as an unforgivable affront to humanity . After repeated diplomatic
protests , Germany agreed to stop . But in 1917 the Germany military leadership decided that `` military necessity '' dictated the unrestricted use of their
submarines . The Kaiser 's advisors felt America was enormously powerful economically but too weak militarily to make a difference . Declaration of war ( edit )
Germany ( edit ) On April 2 , 1917 , Wilson asked a special joint session of Congress to declare war on the German Empire , stating , `` We have no selfish ends
to serve '' .
</item 3>

<item 4>
American entry into World War I
Germany also made a secret offer to help Mexico regain territories lost in the Mexican -- American War in an encoded telegram known as the Zimmermann Telegram ,
which was intercepted by British Intelligence . Publication of that communique outraged Americans just as German U-boats started sinking American merchant ships
in the North Atlantic . Wilson then asked Congress for `` a war to end all wars '' that would `` make the world safe for democracy '' , and Congress voted to
declare war on Germany on April 6 , 1917 . On December 7 , 1917 , the U.S. declared war on Austria - Hungary . U.S. troops began arriving on the Western Front
in large numbers in 1918 . Contents ( hide ) 1 Main issues 1.1 Naval blockade 1.1. 1 The strategy behind the blockade 1.2 Business considerations 1.3 Views of
the elites 2 Public opinion 2.1 Parties 2.2 Workers , farmers , and African Americans 2.3 South 2.4 German Americans 2.5 Christian churches and pacifists 2.6
Jewish Americans 2.7 Irish - Americans 2.
</item 4>

<item 5>
After more than two years of neutrality efforts by President Woodrow Wilson, the United States entered World War I in April 1917. Neutrality remained popular,
especially among Irish, German and Scandinavian Americans, women, and many church leaders. But reports of German atrocities in Belgium and the 1915 sinking of
the Lusitania turned opinion against Germany. German Americans continued to advocate neutrality, yet faced growing exclusion and harassment; pacifist religious
groups and women’s organizations also opposed intervention.
</item 5>

<item 6>
American entry into World War I
As U.S. president , it was Wilson who made the key policy decisions over foreign affairs : while the country was at peace , the domestic economy ran on a
laissez - faire basis , with American banks making huge loans to Britain and France -- funds that were in large part used to buy munitions , raw materials , and
food from across the Atlantic . Until 1917 , Wilson made minimal preparations for a land war and kept the United States Army on a small peacetime footing ,
despite increasing demands for enhanced preparedness . He did however expand the United States Navy . In 1917 , with Russia experiencing political upheaval
following widespread disillusionment there over the war , and with Britain and France low on credit , Germany appeared to have the upper hand in Europe , while
Germany 's ally , the Ottoman Empire , clung stubbornly to its possessions in the Middle East . In the same year , Germany decided to resume unrestricted
submarine warfare against any vessel approaching British waters ; this attempt to starve Britain into surrender was balanced against the knowledge that it would
almost certainly bring the United States into the war .
</item 6>

<item 7>
American entry into World War I
American entry into World war I - wikipedia American entry into World war I Jump to : navigation , search The American entry into World War I came in April 1917
, after more than two and a half years of efforts by President Woodrow Wilson to keep the United States out of the war . Apart from an Anglophile element urging
early support for the British , American public opinion reflected that of the president : the sentiment for neutrality was particularly strong among Irish
Americans , German Americans and Scandinavian Americans , as well as among church leaders and among women in general . On the other hand , even before World War
I had broken out , American opinion had been more negative toward Germany than towards any other country in Europe . Over time , especially after reports of
atrocities in Belgium in 1914 and following the sinking of the passenger liner RMS Lusitania in 1915 , the American people increasingly came to see Germany as
the aggressor in Europe . As U.S.
</item 7>

<item 8>
American entry into World War I
The solution was a third route , a `` peace without victory '' , according to Wilson . On April 6 , 1917 , Congress declared war . In the Senate , the
resolution passed 82 to 6 , with Senators Harry Lane , William J. Stone , James Vardaman , Asle Gronna , Robert M. La Follette , Sr. , and George W. Norris
voting against it . In the House , the declaration passed 373 to 50 , with Claude Kitchin , a senior Democrat , notably opposing it . Another opponent was
Jeannette Rankin , who alone voted against entry into both World War I and World War II . Nearly all of the opposition came from the West and the Midwest .
Austria - Hungary ( edit ) The United States Senate , in a 74 to 0 vote , declared war on Austria - Hungary on December 7 , 1917 , citing Austria - Hungary 's
severing of diplomatic relations with the United States , its use of unrestricted submarine warfare and its alliance with Germany . The declaration passed in
the United States House of Representatives by a vote of 365 to 1 .
</item 8>

<item 9>
American entry into World War I
6 Jewish Americans 2.7 Irish - Americans 2.8 Pro-Allied immigrants 2.9 Popular pacifism 2.10 German agents 3 Preparedness movement 3.1 Size of military 3.2 Navy
4 Decision for war 4.1 Decision making 4.2 Zimmermann Telegram 4.3 Sinking of American merchant ships 5 Public opinion , moralism , and national interest 6
Declaration of war 6.1 Germany 6.2 Austria - Hungary 7 See also 8 Footnotes 9 Bibliography 9.1 Historiography 10 Primary sources 11 External links Main issues (
edit ) Further information : Diplomatic history of World War I and Presidency of Woodrow Wilson Naval blockade ( edit ) Britain used its large navy to prevent
cargo vessels entering German ports , mainly by intercepting them in the North Sea between the coasts of Scotland and Norway . The wider sea approaches to
Britain and France , their distance from German harbours and the smaller size of the German surface fleet all made it harder for Germany to reciprocate .
</item 9>

<item 10>
American entry into World War I
After February 1 , the communique noted , German U-boats would sink without warning belligerent and neutral ships found in a designated zone comprising waters
around Great Britain , France , and Italy , and in the eastern Mediterranean . The Admiralty made one minor exception : it would permit one American steamer a
week to sail between New York and Falmouth ( ... ) . Initially Germany would grant a period of grace , during which its submarines would not harm neutral ships
that either were en route to the war zone or had already arrived . Jump up ^ Compare : Doenecke , Justus D. ( 2011 ) . Nothing Less Than War : A New History of
America 's Entry Into World War I. Studies in Conflict , Diplomacy and Peace Series . University Press of Kentucky . p. 286 . ISBN 978 - 0 - 8131 - 3002 - 6 .
Retrieved 2015 - 12 - 07 . Several factors led to Wilson 's choice . Germany 's U-boat warfare was paramount .
</item 10>

<item 11>
American entry into World War I
To make the conflict seem like a better idea , he painted the conflict idealistically , stating that the war would `` make the world safe for democracy '' and
later that it would be a `` war to end war '' . The United States had a moral responsibility to enter the war , Wilson proclaimed . The future of the world was
being determined on the battlefield , and American national interest demanded a voice . Wilson 's definition of the situation won wide acclaim , and , indeed ,
has shaped America 's role in world and military affairs ever since . Wilson believed that if the Central Powers won , the consequences would be bad for the
United States . Germany would have dominated the continent and perhaps would gain control of the seas as well . Latin America could well have fallen under
Berlin 's control . The dream of spreading democracy , liberalism , and independence would have been shattered . On the other hand , if the Allies had won
without help , there was a danger they would carve up the world without regard to American commercial interests . They were already planning to use government
subsidies , tariff walls , and controlled markets to counter the competition posed by American businessmen .
</item 11>

<item 12>
American entry into World War I
Jump up ^ Cooper , Woodrow Wilson ( 2011 ) pp. 378 -- 79 Jump up ^ Thomas Boghardt , The Zimmermann Telegram : Intelligence , Diplomacy , and America 's Entry
into World War I ( 2012 ) Excerpt and text search , summarized in Thomas Boghardt 's The Zimmermann Telegram : Diplomacy , Intelligence and The American Entry
into World War I ( 2003 ) online Jump up ^ Compare : Doenecke , Justus D. ( 2011 ) . Nothing Less Than War : A New History of America 's Entry Into World War I.
Studies in Conflict , Diplomacy and Peace Series . University Press of Kentucky . p. 250 . ISBN 978 - 0 - 8131 - 3002 - 6 . Retrieved 2015 - 12 - 07 . On
January 31 , Ambassador Bernstorff presented ( ... ) Germany 's response to Wilson 's recent ' peace without victory ' plea ( ... ) : his nation was about to
launch an unrestricted submarine campaign , thereby declaring total maritime war against all neutrals .
</item 12>

<item 13>
Wilson’s proposed “peace without victory” gave way to U.S. entry into World War I: Congress declared war on Germany on April 6, 1917, by 82–6 in the Senate and
373–50 in the House. Opposition was concentrated in the West and Midwest; Jeannette Rankin opposed both world wars. On December 7, 1917, Congress also declared
war on Austria-Hungary, citing its submarine warfare, break in diplomatic relations, and
</item 13>

<item 14>
Germany’s January 31, 1917 announcement of unrestricted U-boat warfare—threatening neutral shipping—was a central catalyst for U.S. entry into World War I; one
cited historian argues Wilson likely would not have called for arms without it. The Zimmermann Telegram and earlier submarine attacks, including the Lusitania,
also feature in accounts of the decision. On April 2, Wilson urged Congress to declare war and called for stronger armed forces and cooperation with Germany’s
enemies. Sources
</item 14>

<item 15>
American entry into World War I
1971 . Safford , Jeffrey J. Wilsonian Maritime Diplomacy , 1913 -- 1921 . 1978 . Smith , Daniel . The Great Departure : The United States and World War I , 1914
-- 1920 . 1965 . Sterba , Christopher M. Good Americans : Italian and Jewish Immigrants during the First World War . 2003 . 288 pp. online edition ISBN 0 - 19 -
514754 - 5 OCLC 49576532 Tuchman , Barbara W. ( 1985 ) . The Zimmermann Telegram . ISBN 0 - 345 - 32425 - 0 . Tucker , Robert W. Woodrow Wilson and the Great
War : Reconsidering America 's Neutrality , 1914 -- 1917 . 2007 . ISBN 978 - 0 - 8139 - 2629 - 2 Unger , Nancy C. Fighting Bob La Follette : The Righteous
Reformer Chapel Hill : University of North Carolina Press , 2000 .
</item 15>

<item 16>
American entry into World War I
International Encyclopedia of the First World War . NY Times main headline , April 2 , 1917 , President Calls for War Declaration , Stronger Navy , New Army of
500,000 Men , Full Cooperation With Germany 's Foes President Wilson 's War Address Map of Europe at the time of the US declaration of war on Germany at
omniatlas.com World War I : Declarations of War from Around the Globe - How America Entered the Great War Today in History : U.S.
</item 16>

<item 17>
American entry into World War I
Sinking of American merchant ships ( edit ) In early 1917 Berlin forced the issue . Its declared decision on 31 January 1917 to target neutral shipping in a
designated war - zone became the immediate cause of the entry of the United States into the war . Five American merchant ships went down in March . Outraged
public opinion now overwhelmingly supported Wilson when he asked Congress for a declaration of war on April 2 , 1917 . Public opinion , moralism , and national
interest ( edit ) Historians such as Ernest R. May have approached the process of American entry into the war as a study in how public opinion changed radically
in three years ' time . In 1914 most Americans called for neutrality , seeing the war a dreadful mistake and were determined to stay out . By 1917 the same
public felt just as strongly that going to war was both necessary and wise . Military leaders had little to say during this debate , and military considerations
were seldom raised . The decisive questions dealt with morality and visions of the future . The prevailing attitude was that America possessed a superior moral
position as the only great nation devoted to the principles of freedom and democracy .
</item 17>

<item 18>
American entry into World War I
252 -- 282 . ^ Jump up to : H.J. Res. 169 : Declaration of War with Austria - Hungary , WWI , United States Senate ^ Jump up to : Jennifer K. Elsea ; Matthew C.
Weed ( April 18 , 2014 ) . `` Declarations of War and Authorizations for the Use of Military Force : Historical Background and Legal Implications '' ( PDF ) .
p. 9 . Archived from the original ( PDF ) on August 10 , 2006 . Retrieved July 21 , 2014 . Jump up ^ Eric W. Osborne , Britain 's economic blockade of Germany ,
1914 -- 1919 ( 2004 ) Jump up ^ Ernest May , The World War and American Isolation , 1914 -- 1917 ( 1959 ) p. 115 quote from Dec 1914 . Jump up ^ C.R.M.F.
Cruttwell , A history of the Great War , 1914 -- 1918 ( 2007 ) p. 191 Jump up ^ Edward House , The intimate papers of Colonel House : Vol 2 ( 1928 ) p.
</item 18>

<item 19>
American entry into World War I
Germany 's U-boat warfare was paramount . Had it not been for Berlin 's announcement of January 31 , the president probably would not have issued a call to arms
. Jump up ^ Justus D. Doenecke , Nothing Less Than War : A New History of America 's Entry into World War I ( 2011 ) ch 10 ^ Jump up to : May , Ernest R. ( 1966
) . The World War and American isolation , 1914 -- 1917 . Jump up ^ Knock , Thomas J. ( 1995 ) . To End All Wars : Woodrow Wilson and the Quest for a New World
Order . Jump up ^ Syrett , Harold C. ( 1945 ) . `` The Business Press and American Neutrality , 1914 -- 1917 '' . Mississippi Valley Historical Review . 32 ( 2
) : 215 -- 230 . doi : 10.2307 / 1898209 . JSTOR 1898209 .
</item 19>

<item 20>
American entry into World War I
51 ( 2 ) : 194 -- 215 . doi : 10.1111 / j. 1467 - 8497.2005. 00370. x . Jump up ^ `` World War I facts , information , pictures Encyclopedia.com articles about
World War I '' . Encyclopedia.com . Retrieved 2016 - 11 - 06 . Jump up ^ Scott Manning ( 2007 - 01 - 04 ) . `` World War I : Troop Statistics '' .
Scottmanning.com . Retrieved 2016 - 11 - 06 . Jump up ^ Chambers 93 ; Weigley Army 345 Jump up ^ Very few young men from wealthy or prominent families
considered a career in the Army or Navy then or at any time in American history . The highest social background of cadets , exemplified by George Patton , West
Point 1909 , and Lucius Clay , 1918 , was oldest son of a locally prominent family . Jump up ^ Link , Woodrow Wilson , pp.
</item 20>
=== END ITEM id=3120934412b1f7b9 ===

=== ITEM id=03f1e762369686da ===
Gold sentences and facts:
Sentence 0: Only Mexico , Italy , France , Germany ( West Germany until shortly after the 1990 World Cup ) and Brazil have hosted the event on two occasions . Mexico City 's Estadio Azteca and Rio de Janeiro 's Maracanã are the only venues ever to have hosted two FIFA World Cup finals . Only the 2002 FIFA World Cup had more than one host , being split between Japan and South Korea .
  Fact 0.0: Only Mexico has hosted the event on two occasions.
  Fact 0.1: Only Italy has hosted the event on two occasions.
  Fact 0.2: Only France has hosted the event on two occasions.
  Fact 0.3: Only Germany has hosted the event on two occasions.
  Fact 0.4: Only Brazil has hosted the event on two occasions.
  Fact 0.5: Germany's hosting covers West Germany until shortly after the 1990 World Cup.
  Fact 0.6: Mexico City's Estadio Azteca is one of the only venues ever to have hosted two FIFA World Cup finals.
  Fact 0.7: Rio de Janeiro's Maracanã is one of the only venues ever to have hosted two FIFA World Cup finals.
  Fact 0.8: Estadio Azteca and the Maracanã are the only venues ever to have hosted two FIFA World Cup finals.
  Fact 0.9: Only the 2002 FIFA World Cup had more than one host.
  Fact 0.10: The 2002 FIFA World Cup was split between Japan and South Korea.

Retrieved items:
<item 1>
FIFA World Cup hosts
8 21 Group stage South Africa 50 % 5 − 2 − 0.7 Win % → Every draw counted as a half win . Wins on penalty shootouts are counted as draws . References ( edit )
Jump up ^ `` History of 1930 World Cup '' . BBC Sport. April 11 , 2002 . Retrieved 13 April 2006 . Jump up ^ France 1938 , FIFA World Cup site . Retrieved on
April 13 , 2006 . Jump up ^ Brazil 1950 , FIFA World Cup site . Retrieved on April 13 , 2006 . Jump up ^ `` FIFA World Cup TM host announcement decision '' (
PDF ) . FIFA.com . Retrieved 1 March 2018 . ^ Jump up to : Norlin , pp. 24 -- 25 Jump up ^ `` FIFA World Cup : host announcement decision '' ( PDF ) . FIFA. 12
March 2009 . Retrieved 2 October 2011 .
</item 1>

<item 2>
FIFA World Cup hosts
The vote was held in Zürich ( for the third straight time ) on 4 July 1988 . The United States won the bid by receiving a little over half of the votes by the
Exco members . Results : United States , 10 votes Morocco , 7 votes Brazil , 2 votes Chile withdrew 1998 FIFA World Cup ( edit ) Main article : 1998 FIFA World
Cup Bids : England France Germany Morocco Switzerland This vote was held in Zürich for the fourth straight time on 1 July 1992 . Only one round of voting was
required to have France assume the hosting job over Morocco . Result : France , 12 votes Morocco , 7 votes Switzerland withdrew England withdrew Germany
withdrew 2002 FIFA World Cup ( edit ) Main article : 2002 FIFA World Cup Bids : South Korea / Japan Mexico On 31 May 1996 , the hosting selection meeting was
held in Zürich for the fifth straight time . A joint bid was formed between Japan and South Korea , and the bid was `` voted by acclamation '' , an oral vote
without ballots . The first joint bid of the World Cup was approved , edging out Mexico .
</item 2>

<item 3>
FIFA World Cup hosts
9 2.1 Champion England 1966 6 5 0 92 % 11 8 1.3 1.8 Champion Italy 1934 5 0 90 % 12 9 1.8 2.4 5 Champion West Germany 7 6 0 86 % 13 9 1.3 1.9 6 Champion
Argentina 1978 7 5 79 % 15 9 1.3 2.1 7 Runner - up Brazil 1950 6 75 % 22 6 16 2.7 3.7 8 Runner - up Sweden 1958 6 75 % 12 7 5 0.8 9 Third place Italy 1990 7 6 0
93 % 10 8 1.1 1.4 10 Third place Germany 2006 7 5 79 % 14 6 8 1.1 11 Third place Chile 1962 6 0 67 % 10 8 0.33 1.
</item 3>

<item 4>
FIFA World Cup hosts
FIFA World Cup bids 1930 Hungary Italy Netherlands Spain Sweden Uruguay 1934 Italy Sweden 1938 Argentina France Germany 1942 Brazil Germany 1946 None 1950
Brazil 1954 Switzerland 1958 Sweden 1962 Argentina Chile West Germany 1966 England West Germany Spain 1970 Argentina Mexico Italy Netherlands Spain West Germany
1978 Argentina Mexico 1982 Spain West Germany 1986 Canada Colombia Mexico United States 1990 Austria England France Greece Italy Soviet Union West Germany
Yugoslavia 1994 Brazil Morocco United States 1998 France Morocco Switzerland 2002 Japan -- South Korea Mexico 2006 Brazil England Germany Morocco South Africa
Egypt Libya -- Tunisia Morocco Nigeria South Africa 2014 Brazil Colombia 2018 Belgium -- Netherlands England Portugal -- Spain Russia 2022 Australia Japan Qatar
South Korea United States 2026 Canada -- Mexico -- United States Morocco 2030 Argentina -- Paraguay -- Uruguay England Notes : Bold entries are those chosen as
hosts Event cancelled due to World War II Colombia withdrew after being award event , which was re-awarded to Mexico Retrieved from ``
https://en.wikipedia.org/w/index.
</item 4>

<item 5>
FIFA World Cup hosts
33 1.3 12 Fourth place South Korea 2002 7 57 % 8 6 0.3 1.1 13 Fourth place Brazil 2014 7 57 % 11 14 − 3 − 0.4 1.57 14 Quarter - final Mexico 1986 5 0 80 % 6 0.8
15 Quarter - final Mexico 1970 63 % 6 0.5 1.5 16 Quarter - final Switzerland 1954 0 50 % 11 11 0 0 2.8 17 Quarter - final France 1938 0 50 % 0 0 18 Second round
Spain 1982 5 40 % 5 − 1 − 0.2 0.8 19 Round of 16 Japan 2002 63 % 5 0.5 1.25 20 Round of 16 United States 1994 38 % − 1 − 0.3 0.8 21 Group stage South Africa 50
% 5 − 2 − 0.
</item 5>

<item 6>
FIFA World Cup hosts
Both Argentina and Uruguay thus boycotted the tournament . The first tournament following World War II , held in Brazil in 1950 , had three teams withdraw due
to either financial problems or disagreements with the organization . To avoid any future boycotts or controversy , FIFA began a pattern of alternation between
the Americas and Europe , which continued until the 2002 FIFA World Cup in Asia . The system evolved so that the host country is now chosen in a vote by FIFA 's
Council ( former Executive Committee ) . This is done under an exhaustive ballot system . The decision is currently made roughly seven years in advance of the
tournament , though the hosts for the 2022 tournament were chosen at the same time as those for the 2018 tournament . Only Mexico , Italy , France , Germany (
West Germany until shortly after the 1990 World Cup ) and Brazil have hosted the event on two occasions . Mexico City 's Estadio Azteca and Rio de Janeiro 's
Maracanã are the only venues ever to have hosted two FIFA World Cup finals . Only the 2002 FIFA World Cup had more than one host , being split between Japan and
South Korea .
</item 6>

<item 7>
FIFA World Cup hosts
1962 , 1966 , 1974 , 1982 , 2006 Argentina 5 1938 , 1962 , 1970 , 1978 , 2030 Mexico 1970 , 1978 , 1986 , 2002 , 2026 Morocco 1994 , 1998 , 2006 , 2010 , 2026
Spain 1930 , 1966 , 1974 , 1982 , 2018 Brazil 1950 , 1994 , 2006 , 2014 England 1966 , 1990 , 2006 , 2018 United States 1986 , 1994 , 2022 , 2026 Italy 1930 ,
1934 , 1990 Japan 1970 , 2002 , 2022 Canada 1986 , 2026 Chile 1962 , 2014 Colombia 1986 , 2014 France 1938 , 1998 Netherlands 1930 , 2018 Russia 1990 , 2018
South Africa 2006 , 2010 South Korea 2002 , 2022 Switzerland 1954 ,
</item 7>

<item 8>
FIFA World Cup hosts
BBC SPORT. 29 October 2007 . Jump up ^ `` Blatter announces what 's to come '' . FIFA. 7 June 2010 . Archived from the original on 30 April 2011 . Jump up ^ ``
Iberian threat to England 's 2018 World Cup bid '' . ESPNsoccernet. 27 November 2007 . Jump up ^ `` Australia Drops Out of Race to Host 2018 World Cup '' . BBC
. 10 June 2010 . Jump up ^ `` Russia and Qatar to host 2018 and 2022 FIFA World Cups , respectively '' . FIFA. 2 December 2010 . Jump up ^ `` Temarii to appeal
against suspension '' . ESPN . 30 November 2010 . Jump up ^ `` Valcke denies 2022 ' bought ' claim '' . BBC News . 30 May 2011 . Jump up ^ Sports Illustrated ,
`` Sorry Soccer '' , 23 May 2011 , p. 16 . Jump up ^ `` FIFA tight - lipped over whistleblower '' . Al Jazeera. 11 July 2011 .
</item 8>

<item 9>
FIFA World Cup hosts
1938 Brazil 1950 Switzerland 1954 Sweden 1958 Chile 1962 England 1966 Mexico 1970 West Germany 1974 Argentina 1978 Spain 1982 Mexico 1986 Italy 1990 United
States 1994 France 1998 South Korea / Japan 2002 Germany 2006 South Africa 2010 Brazil 2014 Russia 2018 Qatar 2022 2026 2030 2034 Qualification 1930 1934 1938
1950 1954 1958 1962 1966 1970 1978 1982 1986 1990 1994 1998 2002 2006 2014 2018 Finals 1930 1934 1938 1950 1954 1958 1962 1966 1970 1978 1982 1986 1990 1994
1998 2002 2006 2014 2018 Squads 1930 1934 1938 1950 1954 1958 1962 1966 1970 1978 1982 1986
</item 9>

<item 10>
FIFA World Cup hosts
The first joint bid of the World Cup was approved , edging out Mexico . Results : South Korea / Japan ( joint bid , voted by acclamation ) Mexico The 2002 FIFA
World Cup was co-hosted in Asia for the first time by South Korea and Japan ( the final was held in Japan ) . Initially , the two Asian countries were
competitors in the bidding process . But just before the vote , they agreed with FIFA to co-host the event . However , the rivalry and distance between them led
to organizational and logistical problems . FIFA has said that co-hosting is not likely to happen again , and in 2004 officially stated that its statutes did
not allow co-hosting bids . 2006 FIFA World Cup ( edit ) Main article : 2006 FIFA World Cup Bids : Brazil England Germany Morocco South Africa On 6 July 2000 ,
the host selection meeting was held for the sixth straight time in Zürich . Brazil withdrew its bid three days before the vote , and the field was narrowed to
four . This was the first selection in which more than one vote round was required . Three votes were eventually needed .
</item 10>

<item 11>
FIFA World Cup hosts
Contents ( hide ) 1 List of hosts 2 1930 FIFA World Cup 3 1934 FIFA World Cup 4 1938 FIFA World Cup 5 Cancelled FIFA World Cups 1942 and 1946 6 1950 and 1954
FIFA World Cups 6.1 1949 bid 6.2 1951 bid 7 1958 FIFA World Cup 8 1962 FIFA World Cup 9 1966 FIFA World Cup 10 1970 FIFA World Cup 11 1974 , 1978 , 1982 FIFA
World Cups 11.1 1974 results 11.2 1978 results 11.3 1982 results 12 1986 FIFA World Cup 13 1990 FIFA World Cup 14 1994 FIFA World Cup 15 1998 FIFA World Cup 16
2002 FIFA World Cup 17 2006 FIFA World Cup 17.1 Controversy 18 2010 FIFA World Cup 18.1 Controversy 19 2014 FIFA World Cup 20 2018 and 2022 FIFA World Cups 20.1
Accusations of bribery 21
</item 11>

<item 12>
FIFA World Cup hosts
FIFA World Cup hosts - wikipedia FIFA World Cup hosts Jump to : navigation , search Map of FIFA World Cup final hosts , 1930 -- 2014 . Dark green : twice ;
middle green : once ; light green : planned until 2022 Sixteen countries have been FIFA World Cup hosts in the competition 's twenty tournaments since the
inaugural World Cup in 1930 . The organization at first awarded hosting to countries at meetings of FIFA 's congress . The choice of location was controversial
in the earliest tournaments , given the three - week boat journey between South America and Europe , the two centers of strength in football at the time . The
decision to hold the first cup in Uruguay , for example , led to only four European nations competing . The next two World Cups were both held in Europe . The
decision to hold the second of these , the 1938 FIFA World Cup , in France was controversial , as the South American countries had been led to understand that
the World Cup would rotate between the two continents . Both Argentina and Uruguay thus boycotted the tournament .
</item 12>

<item 13>
FIFA World Cup hosts
( PDF ) . PricewaterhouseCoopers . May 2010 . pp. 6 -- 7 . Retrieved 2 August 2014 . Jump up ^ Smallwood , John ( 11 June 2014 ) . `` Ultimate home field
advantage : Host nation luck '' . Philadelphia Daily News . Retrieved 2 August 2014 . External links ( edit ) FIFA World Cup Host Announcement Decision ( PDF )
FIFA World Cup hosts 1930 : Uruguay 1934 : Italy 1938 : France 1950 : Brazil 1954 : Switzerland 1958 : Sweden 1962 : Chile 1966 : England 1970 : Mexico 1974 :
West Germany 1978 : Argentina 1982 : Spain 1986 : Mexico 1990 : Italy 1994 : United States 1998 : France 2002 : South Korea & Japan 2006 : Germany 2010 : South
Africa 2014 : Brazil 2018 : Russia 2022 : Qatar FIFA World Cup Tournaments Uruguay 1930 Italy 1934 France 1938 Brazil 1950 Switzerland 1954 Sweden 1958 Chile
1962 England
</item 13>

<item 14>
FIFA World Cup hosts
2010 South Korea 2002 , 2022 Switzerland 1954 , 1998 Uruguay 1930 , 2030 Australia 2022 Belgium 2018 Egypt Greece 1990 Hungary 1930 Iran 1990 Libya Paraguay
2030 Portugal 2018 Qatar 2022 Sweden 1958 Tunisia ^ Jump up to : Bid by West Germany , which was joined by East Germany in 1990 to form the reunified nation of
Germany . ^ Jump up to : Joint bid by Argentina , Paraguay and Uruguay . ^ Jump up to : Colombia was originally chosen to host the 1986 World Cup , but withdrew
from hosting due to economic concerns . After a second bidding , Mexico was selected as the replacement host . ^ Jump up to : Joint bid by Canada , Mexico and
the United States . ^ Jump up to : Joint bid by Portugal and Spain . ^ Jump up to : Joint bid by Japan and South Korea . ^ Jump up to : Joint bid by Belgium and
the Netherlands . Jump up ^ Bid by the Soviet Union , which dissolved into multiple countries in 1991 and whose records are inherited by Russia .
</item 14>

<item 15>
FIFA World Cup hosts
The FIFA Executive Committee confirmed it as the host country on 30 October 2007 by a unanimous decision . Result : 2014 FIFA bidding ( majority 12 votes )
Bidders Votes Round 1 Round 2 Brazil N / A N / A Argentina Withdrew Colombia Withdrew 2018 and 2022 FIFA World Cups ( edit ) Further information : 2018 and 2022
FIFA World Cup bids , 2018 FIFA World Cup , and 2022 FIFA World Cup 2018 Bids : Belgium / Netherlands England Spain / Portugal Russia 2022 Bids : Australia
Japan South Korea Qatar United States Wikinews has related news : FIFA receives eleven bids for 2018 and 2022 World Cups FIFA announced on 29 October 2007 that
it will no longer continue with its continental rotation policy , implemented after the 2006 World Cup host selection . The newest host selection policy is that
any country may bid for a World Cup , provided that their continental confederation has not hosted either of the past two World Cups . For the 2018 World Cup
bidding process , this meant that bids from Africa and South America were not allowed .
</item 15>

<item 16>
FIFA World Cup hosts
Again , there was only one round of voting , with England defeating West Germany for the hosting position . Results : England , 34 votes West Germany , 27 votes
Spain withdrew 1970 FIFA World Cup ( edit ) Main article : 1970 FIFA World Cup Bids : Argentina Australia Colombia Japan Mexico Peru The FIFA Congress convened
in Tokyo , Japan on 8 October 1964 . One round of voting saw Mexico win the hosting duties over Argentina . Results : Mexico , 56 votes Argentina , 32 votes
Australia withdrew Colombia withdrew Japan withdrew Peru withdrew 1974 , 1978 , 1982 FIFA World Cups ( edit ) Main articles : 1974 FIFA World Cup , 1978 FIFA
World Cup , and 1982 FIFA World Cup Three hosts for the 1974 , 1978 , and 1982 World Cups were chosen in London , England on 6 July 1966 by the FIFA Congress .
Spain and West Germany , both facing each other in the running for hosting duties for the 1974 and 1982 World Cups , agreed to give one another a hosting job .
</item 16>

<item 17>
FIFA World Cup hosts
^ Jump up to : Joint bid by Libya and Tunisia . Host country performances ( edit ) Further information : National team appearances in the FIFA World Cup It is
widely considered that home advantage is common in the World Cup , with the host team usually performing above average . Of the eight countries that have won
the tournament , only Brazil and Spain were not champions at home , and both England and France had their only titles as hosts . Further , Sweden got to its
only final as hosts of the 1958 tournament , and only the Swedes and Brazilians finished as runner - up in home soil . The host country reached the semi-finals
thirteen times in twenty tournaments , and both Chile and South Korea had their only finishes on the top four at home . Only South Africa in 2010 managed to not
go past the group stage . # Performance Team Year Pld Win % GF GA GD GD / M GF / M Champion Uruguay 1930 0 0 100 % 15 12 3.8 Champion France 1998 7 6 0 93 % 15
13 1.9 2.
</item 17>

<item 18>
FIFA World Cup hosts
1 Accusations of bribery 21 2026 FIFA World Cup 22 2030 FIFA World Cup 23 2034 FIFA World Cup 24 Total bids by country 25 Host country performances 26
References 27 External links List of hosts ( edit ) Year Host Continent Winner 1930 Uruguay South America Uruguay 1934 Italy Europe Italy 1938 France Europe
Italy 1942 Cancelled due to World War II 1946 Cancelled due to World War II 1950 Brazil South America Uruguay 1954 Switzerland Europe West Germany 1958 Sweden
Europe Brazil 1962 Chile South America Brazil 1966 England Europe England 1970 Mexico North America Brazil West Germany Europe West Germany 1978 Argentina South
America Argentina 1982 Spain Europe Italy 1986 Mexico North America Argentina 1990 Italy Europe West Germany 1994 United States North America Brazil 1998 France
Europe France 2002 South Korea / Japan Asia Brazil 2006 Germany Europe Italy South Africa Africa Spain 2014 Brazil South America Germany 2018 Russia Europe 2022
Qatar Asia 2026 TBD 2030 TBD 1930 FIFA World Cup ( edit ) Main article : 1930 FIFA World Cup Bids : Hungary Italy
</item 18>

<item 19>
FIFA World Cup hosts
For the 2022 World Cup bidding process , this meant that bids from South America and Europe were not allowed . Also , FIFA formally allowed joint bids once more
( after they were banned in 2002 ) , due to there being only one organizing committee per joint bid , unlike Korea / Japan , which had two different organizing
committees . Countries that announced their interest included Australia , England , Indonesia , Japan , Qatar , Russia , South Korea , United States , the joint
bid of Spain and Portugal and the joint bid of Belgium and Netherlands . The hosts for both World Cups were announced by the FIFA Executive Committee on 2
December 2010 . Russia was selected to host the 2018 FIFA World Cup , making it the first time that the World Cup will be hosted in Eastern Europe and making it
the biggest country geographically to host the World Cup . Qatar was selected to host the 2022 FIFA World Cup , making it the first time a World Cup will be
held in the Middle East and the second time in Asia . Also , the decision made it the smallest country geographically to host the World Cup .
</item 19>

<item 20>
FIFA World Cup hosts
1962 1966 1970 1978 1982 1986 1990 1994 1998 2002 2006 2014 2018 Seedings 1998 2002 2006 2014 2018 Broadcasters 1998 2002 2006 2014 2018 Bids 2014 2018 and 2022
2026 2030 Records and statistics All - time table Goalscorers top goalscorers finals goalscorers hat - tricks own goals Penalty shoot - outs Player appearances
Red cards Referees Team appearances Teams with no appearances Miscellaneous Awards Balls Economics Final draw History Hosts Mascots Official films Official
songs Organisers Trophy Video games Notes : There was no qualification for the 1930 World Cup as places were given by invitation only . In 1950 , there was no
final ; the article is about the decisive match of the final group stage .
</item 20>
=== END ITEM id=03f1e762369686da ===
