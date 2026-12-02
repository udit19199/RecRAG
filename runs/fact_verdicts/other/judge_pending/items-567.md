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

=== ITEM id=cb276bbc06434cc7 ===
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
Germany also made a secret offer to help Mexico regain territories lost in the Mexican -- American War in an encoded telegram known as the Zimmermann Telegram ,
which was intercepted by British Intelligence . Publication of that communique outraged Americans just as German U-boats started sinking American merchant ships
in the North Atlantic . Wilson then asked Congress for `` a war to end all wars '' that would `` make the world safe for democracy '' , and Congress voted to
declare war on Germany on April 6 , 1917 . On December 7 , 1917 , the U.S. declared war on Austria - Hungary . U.S. troops began arriving on the Western Front
in large numbers in 1918 . Contents ( hide ) 1 Main issues 1.1 Naval blockade 1.1. 1 The strategy behind the blockade 1.2 Business considerations 1.3 Views of
the elites 2 Public opinion 2.1 Parties 2.2 Workers , farmers , and African Americans 2.3 South 2.4 German Americans 2.5 Christian churches and pacifists 2.6
Jewish Americans 2.7 Irish - Americans 2.
</item 1>

<item 2>
American entry into World War I
International Encyclopedia of the First World War . NY Times main headline , April 2 , 1917 , President Calls for War Declaration , Stronger Navy , New Army of
500,000 Men , Full Cooperation With Germany 's Foes President Wilson 's War Address Map of Europe at the time of the US declaration of war on Germany at
omniatlas.com World War I : Declarations of War from Around the Globe - How America Entered the Great War Today in History : U.S.
</item 2>

<item 3>
American entry into World War I
On April 22 , the German Imperial Embassy warned U.S. citizens against boarding vessels to Britain , which would have to face German attack . On May 7 , Germany
torpedoed the British passenger liner RMS Lusitania , sinking her . This act of aggression caused the loss of 1,198 civilian lives , including 128 Americans .
The sinking of a large , unarmed passenger ship , combined with the previous stories of atrocities in Belgium , shocked Americans and turned public opinion
hostile to Germany , although not yet to the point of war . Wilson issued a warning to Germany that it would face `` strict accountability '' if it sank more
neutral U.S. passenger ships . Berlin acquiesced , ordering its submarines to avoid passenger ships . By January 1917 , however , Field Marshal Paul von
Hindenburg and General Erich Ludendorff decided that an unrestricted submarine blockade was the only way to achieve a decisive victory . They demanded that
Kaiser Wilhelm order unrestricted submarine warfare be resumed . Germany knew this decision meant war with the United States , but they gambled that they could
win before America 's potential strength could be mobilized .
</item 3>

<item 4>
American entry into World War I
However , they overestimated how many ships they could sink and thus the extent Britain would be weakened . Finally , they did not foresee that convoys could
and would be used to defeat their efforts . They believed that the United States was so weak militarily that it could not be a factor on the Western Front for
more than a year . The civilian government in Berlin objected , but the Kaiser sided with his military . Business considerations ( edit ) The beginning of war
in Europe coincided with the end of the Recession of 1913 -- 1914 in America . Exports to belligerent nations rose rapidly over the first four years of the War
from $824.8 million in 1913 to $2.25 billion in 1917 . Loans from American financial institutions to the Allied nations in Europe also increased dramatically
over the same period . Economic activity towards the end of this period boomed as government resources aided the production of the private sector . Between 1914
and 1917 , industrial production increased 32 % and GNP increased by almost 20 % . The improvements to industrial production in the United States outlasted the
war .
</item 4>

<item 5>
American entry into World War I
1971 . Safford , Jeffrey J. Wilsonian Maritime Diplomacy , 1913 -- 1921 . 1978 . Smith , Daniel . The Great Departure : The United States and World War I , 1914
-- 1920 . 1965 . Sterba , Christopher M. Good Americans : Italian and Jewish Immigrants during the First World War . 2003 . 288 pp. online edition ISBN 0 - 19 -
514754 - 5 OCLC 49576532 Tuchman , Barbara W. ( 1985 ) . The Zimmermann Telegram . ISBN 0 - 345 - 32425 - 0 . Tucker , Robert W. Woodrow Wilson and the Great
War : Reconsidering America 's Neutrality , 1914 -- 1917 . 2007 . ISBN 978 - 0 - 8139 - 2629 - 2 Unger , Nancy C. Fighting Bob La Follette : The Righteous
Reformer Chapel Hill : University of North Carolina Press , 2000 .
</item 5>

<item 6>
American entry into World War I
Enters World War I ( hide ) Woodrow Wilson 28th President of the United States ( 1913 -- 1921 ) 34th Governor of New Jersey ( 1911 -- 1913 ) 13th President of
Princeton University ( 1902 -- 1910 ) Presidency 1913 inauguration Suffrage Parade 1917 inauguration The New Freedom Clayton Antitrust Act Farm Loan Act Federal
Employees ' Compensation Act Federal Reserve System Federal Reserve Act Federal Income Tax amendment Federal Trade Commission Act Federal Trade Commission
Revenue Act of 1913 Flag Day National Advisory Committee for Aeronautics Occupation of Haiti Bryan -- Chamorro Treaty Philippine Autonomy Act World War I entry
campaigns home front Committee on Public Information Espionage Act of 1917 Selective Service Act of 1917 Four Minute Men Sedition Act of 1918 National War Labor
Board The Inquiry American Commission to Negotiate Peace Paris Peace Conference ,
</item 6>

<item 7>
American entry into World War I
As U.S. president , it was Wilson who made the key policy decisions over foreign affairs : while the country was at peace , the domestic economy ran on a
laissez - faire basis , with American banks making huge loans to Britain and France -- funds that were in large part used to buy munitions , raw materials , and
food from across the Atlantic . Until 1917 , Wilson made minimal preparations for a land war and kept the United States Army on a small peacetime footing ,
despite increasing demands for enhanced preparedness . He did however expand the United States Navy . In 1917 , with Russia experiencing political upheaval
following widespread disillusionment there over the war , and with Britain and France low on credit , Germany appeared to have the upper hand in Europe , while
Germany 's ally , the Ottoman Empire , clung stubbornly to its possessions in the Middle East . In the same year , Germany decided to resume unrestricted
submarine warfare against any vessel approaching British waters ; this attempt to starve Britain into surrender was balanced against the knowledge that it would
almost certainly bring the United States into the war .
</item 7>

<item 8>
American entry into World War I
See also ( edit ) World War I portal Causes of World War I Diplomatic history of World War I United States in World War I United States home front during World
War I Footnotes ( edit ) Jump up ^ Jeanette Keith ( 2004 ) . Rich Man 's War , Poor Man 's Fight : Race , Class , and Power in the Rural South during the First
World War . U. of North Carolina Press . pp. 1 -- 5 . ISBN 978 - 0 - 8078 - 7589 - 6 . Jump up ^ Barnes , Harry Elmer . The Genesis of the World War ( 1925 )
pp. 590 -- 591 Jump up ^ `` World War One '' . BBC History . Jump up ^ Link , Arthur S. ( 1972 ) . Woodrow Wilson and the Progressive Era , 1910 -- 1917 . New
York : Harper & Row . pp. 252 -- 282 . ^ Jump up to : H.J. Res.
</item 8>

<item 9>
American entry into World War I
The solution was a third route , a `` peace without victory '' , according to Wilson . On April 6 , 1917 , Congress declared war . In the Senate , the
resolution passed 82 to 6 , with Senators Harry Lane , William J. Stone , James Vardaman , Asle Gronna , Robert M. La Follette , Sr. , and George W. Norris
voting against it . In the House , the declaration passed 373 to 50 , with Claude Kitchin , a senior Democrat , notably opposing it . Another opponent was
Jeannette Rankin , who alone voted against entry into both World War I and World War II . Nearly all of the opposition came from the West and the Midwest .
Austria - Hungary ( edit ) The United States Senate , in a 74 to 0 vote , declared war on Austria - Hungary on December 7 , 1917 , citing Austria - Hungary 's
severing of diplomatic relations with the United States , its use of unrestricted submarine warfare and its alliance with Germany . The declaration passed in
the United States House of Representatives by a vote of 365 to 1 .
</item 9>

<item 10>
American entry into World War I
252 -- 282 . ^ Jump up to : H.J. Res. 169 : Declaration of War with Austria - Hungary , WWI , United States Senate ^ Jump up to : Jennifer K. Elsea ; Matthew C.
Weed ( April 18 , 2014 ) . `` Declarations of War and Authorizations for the Use of Military Force : Historical Background and Legal Implications '' ( PDF ) .
p. 9 . Archived from the original ( PDF ) on August 10 , 2006 . Retrieved July 21 , 2014 . Jump up ^ Eric W. Osborne , Britain 's economic blockade of Germany ,
1914 -- 1919 ( 2004 ) Jump up ^ Ernest May , The World War and American Isolation , 1914 -- 1917 ( 1959 ) p. 115 quote from Dec 1914 . Jump up ^ C.R.M.F.
Cruttwell , A history of the Great War , 1914 -- 1918 ( 2007 ) p. 191 Jump up ^ Edward House , The intimate papers of Colonel House : Vol 2 ( 1928 ) p.
</item 10>

<item 11>
American entry into World War I
Jump up ^ Cooper , Woodrow Wilson ( 2011 ) pp. 378 -- 79 Jump up ^ Thomas Boghardt , The Zimmermann Telegram : Intelligence , Diplomacy , and America 's Entry
into World War I ( 2012 ) Excerpt and text search , summarized in Thomas Boghardt 's The Zimmermann Telegram : Diplomacy , Intelligence and The American Entry
into World War I ( 2003 ) online Jump up ^ Compare : Doenecke , Justus D. ( 2011 ) . Nothing Less Than War : A New History of America 's Entry Into World War I.
Studies in Conflict , Diplomacy and Peace Series . University Press of Kentucky . p. 250 . ISBN 978 - 0 - 8131 - 3002 - 6 . Retrieved 2015 - 12 - 07 . On
January 31 , Ambassador Bernstorff presented ( ... ) Germany 's response to Wilson 's recent ' peace without victory ' plea ( ... ) : his nation was about to
launch an unrestricted submarine campaign , thereby declaring total maritime war against all neutrals .
</item 11>

<item 12>
American entry into World War I
ISBN 0 - 8078 - 2545 - X OCLC 42861557 Venzon , Anne Cipriano , ed . The United States in the First World War : An Encyclopedia New York : Garland Pub. , 1995 .
ISBN 0 - 8240 - 7055 - 0 OCLC 32013365 Ward , Robert D . `` The Origin and Activities of the National Security League , 1914 -- 1919 . '' Mississippi Valley
Historical Review 47 ( 1960 ) : 51 -- 65 . online at JSTOR Witcover , Jules . Sabotage at Black Tom : Imperial Germany 's Secret War in America . Chapel Hill ,
NC : Algonquin Books of Chapel Hill , 1989 . ISBN 0 - 912697 - 98 - 9 OCLC 18379558 Historiography ( edit ) Doenecke , Justus D. `` Neutrality Policy and the
Decision for War . '' in Ross Kennedy ed. , A Companion to Woodrow Wilson ( 2013 ) pp.
</item 12>

<item 13>
American entry into World War I
Bourne believes elites knew full well what going to war would entail and the price in American lives it would cost . If American elites could portray the United
States ' role in the war as noble , they could convince the generally isolationist American public war would be acceptable . Above all , American attitudes
towards Germany focused on the U-boats ( submarines ) , which sank the Lusitania in 1915 and other passenger ships `` without warning '' . That appeared to
Americans as an unacceptable challenge to America 's rights as a neutral country , and as an unforgivable affront to humanity . After repeated diplomatic
protests , Germany agreed to stop . But in 1917 the Germany military leadership decided that `` military necessity '' dictated the unrestricted use of their
submarines . The Kaiser 's advisors felt America was enormously powerful economically but too weak militarily to make a difference . Declaration of war ( edit )
Germany ( edit ) On April 2 , 1917 , Wilson asked a special joint session of Congress to declare war on the German Empire , stating , `` We have no selfish ends
to serve '' .
</item 13>

<item 14>
American entry into World War I
51 ( 2 ) : 194 -- 215 . doi : 10.1111 / j. 1467 - 8497.2005. 00370. x . Jump up ^ `` World War I facts , information , pictures Encyclopedia.com articles about
World War I '' . Encyclopedia.com . Retrieved 2016 - 11 - 06 . Jump up ^ Scott Manning ( 2007 - 01 - 04 ) . `` World War I : Troop Statistics '' .
Scottmanning.com . Retrieved 2016 - 11 - 06 . Jump up ^ Chambers 93 ; Weigley Army 345 Jump up ^ Very few young men from wealthy or prominent families
considered a career in the Army or Navy then or at any time in American history . The highest social background of cadets , exemplified by George Patton , West
Point 1909 , and Lucius Clay , 1918 , was oldest son of a locally prominent family . Jump up ^ Link , Woodrow Wilson , pp.
</item 14>

<item 15>
American entry into World War I
Sinking of American merchant ships ( edit ) In early 1917 Berlin forced the issue . Its declared decision on 31 January 1917 to target neutral shipping in a
designated war - zone became the immediate cause of the entry of the United States into the war . Five American merchant ships went down in March . Outraged
public opinion now overwhelmingly supported Wilson when he asked Congress for a declaration of war on April 2 , 1917 . Public opinion , moralism , and national
interest ( edit ) Historians such as Ernest R. May have approached the process of American entry into the war as a study in how public opinion changed radically
in three years ' time . In 1914 most Americans called for neutrality , seeing the war a dreadful mistake and were determined to stay out . By 1917 the same
public felt just as strongly that going to war was both necessary and wise . Military leaders had little to say during this debate , and military considerations
were seldom raised . The decisive questions dealt with morality and visions of the future . The prevailing attitude was that America possessed a superior moral
position as the only great nation devoted to the principles of freedom and democracy .
</item 15>

<item 16>
American entry into World War I
Germany 's U-boat warfare was paramount . Had it not been for Berlin 's announcement of January 31 , the president probably would not have issued a call to arms
. Jump up ^ Justus D. Doenecke , Nothing Less Than War : A New History of America 's Entry into World War I ( 2011 ) ch 10 ^ Jump up to : May , Ernest R. ( 1966
) . The World War and American isolation , 1914 -- 1917 . Jump up ^ Knock , Thomas J. ( 1995 ) . To End All Wars : Woodrow Wilson and the Quest for a New World
Order . Jump up ^ Syrett , Harold C. ( 1945 ) . `` The Business Press and American Neutrality , 1914 -- 1917 '' . Mississippi Valley Historical Review . 32 ( 2
) : 215 -- 230 . doi : 10.2307 / 1898209 . JSTOR 1898209 .
</item 16>

<item 17>
American entry into World War I
American entry into World war I - wikipedia American entry into World war I Jump to : navigation , search The American entry into World War I came in April 1917
, after more than two and a half years of efforts by President Woodrow Wilson to keep the United States out of the war . Apart from an Anglophile element urging
early support for the British , American public opinion reflected that of the president : the sentiment for neutrality was particularly strong among Irish
Americans , German Americans and Scandinavian Americans , as well as among church leaders and among women in general . On the other hand , even before World War
I had broken out , American opinion had been more negative toward Germany than towards any other country in Europe . Over time , especially after reports of
atrocities in Belgium in 1914 and following the sinking of the passenger liner RMS Lusitania in 1915 , the American people increasingly came to see Germany as
the aggressor in Europe . As U.S.
</item 17>

<item 18>
American entry into World War I
Size of military ( edit ) Americans felt an increasing need for a military that could command respect . As one editor put it , `` The best thing about a large
army and a strong navy is that they make it so much easier to say just what we want to say in our diplomatic correspondence . '' Berlin thus far had backed down
and apologized when Washington was angry , thus boosting American self - confidence . America 's rights and America 's honor increasingly came into focus . The
slogan `` Peace '' gave way to `` Peace with Honor '' . The Army remained unpopular , however . A recruiter in Indianapolis noted that , `` The people here do
not take the right attitude towards army life as a career , and if a man joins from here he often tries to go out on the quiet '' . The Preparedness movement
used its easy access to the mass media to demonstrate that the War Department had no plans , no equipment , little training , no reserve , a laughable National
Guard , and a wholly inadequate organization for war . Motion pictures like The Battle Cry of Peace ( 1915 ) depicted invasions of the American homeland that
demanded action .
</item 18>

<item 19>
American entry into World War I
After February 1 , the communique noted , German U-boats would sink without warning belligerent and neutral ships found in a designated zone comprising waters
around Great Britain , France , and Italy , and in the eastern Mediterranean . The Admiralty made one minor exception : it would permit one American steamer a
week to sail between New York and Falmouth ( ... ) . Initially Germany would grant a period of grace , during which its submarines would not harm neutral ships
that either were en route to the war zone or had already arrived . Jump up ^ Compare : Doenecke , Justus D. ( 2011 ) . Nothing Less Than War : A New History of
America 's Entry Into World War I. Studies in Conflict , Diplomacy and Peace Series . University Press of Kentucky . p. 286 . ISBN 978 - 0 - 8131 - 3002 - 6 .
Retrieved 2015 - 12 - 07 . Several factors led to Wilson 's choice . Germany 's U-boat warfare was paramount .
</item 19>

<item 20>
American entry into World War I
International Encyclopedia of the First World War . Strauss , Lon : Social Conflict and Control , Protest and Repression ( USA ) , in : 1914 - 1918 - online .
International Encyclopedia of the First World War . Little , Branden : Making Sense of the War ( USA ) , in : 1914 - 1918 - online . International Encyclopedia
of the First World War . Miller , Alisa : Press / Journalism ( USA ) , in : 1914 - 1918 - online . International Encyclopedia of the First World War . Wells ,
Robert A. : Propaganda at Home ( USA ) , in : 1914 - 1918 - online . International Encyclopedia of the First World War .
</item 20>
=== END ITEM id=cb276bbc06434cc7 ===

=== ITEM id=2b862fd9f43f32be ===
Gold sentences and facts:
Sentence 0: Roger Federer was the defending champion and successfully defended his title , defeating Marin Čilić in the final , 6 -- 2 , 6 -- 7 , 6 -- 3 , 3 -- 6 , 6 -- 1 . It was Federer 's 20th Grand Slam singles title and record - equalling sixth Australian Open men 's singles title ( tied with Roy Emerson and Novak Djokovic ) . With the win , Federer became the first male player to win at least six titles at two Grand Slam tournaments ( six at the Australian Open and eight at Wimbledon ) . Federer became the oldest man to win a Grand Slam singles title in the Open era since Ken Rosewall in 1972 . The time span between Federer 's first Grand slam glory at Wimbledon and this latest , almost 15 years , is an Open era record in the men 's singles field . This was also the 10th time that Federer has defended a Grand Slam title , with the previous time being at the 2008 US Open . Čilić became the first Croatian player to reach a singles final at the Australian Open .
  Fact 0.0: Roger Federer was the defending champion.
  Fact 0.1: Roger Federer successfully defended his title.
  Fact 0.2: Roger Federer defeated Marin Čilić in the final.
  Fact 0.3: The final score was 6-2, 6-7, 6-3, 3-6, 6-1.
  Fact 0.4: The win was Roger Federer's 20th Grand Slam singles title.
  Fact 0.5: The win was Roger Federer's record-equalling sixth Australian Open men's singles title.
  Fact 0.6: Roger Federer's sixth Australian Open men's singles title tied him with Roy Emerson and Novak Djokovic.
  Fact 0.7: With the win, Roger Federer became the first male player to win at least six titles at two Grand Slam tournaments.
  Fact 0.8: Roger Federer won six of those titles at the Australian Open.
  Fact 0.9: Roger Federer won eight of those titles at Wimbledon.
  Fact 0.10: Roger Federer became the oldest man to win a Grand Slam singles title in the Open era since Ken Rosewall won one in 1972.
  Fact 0.11: The time span between Roger Federer's first Grand Slam title at Wimbledon and his latest Grand Slam title is almost 15 years.
  Fact 0.12: That time span is an Open era record in men's singles.
  Fact 0.13: This was Roger Federer's 10th defense of a Grand Slam title.
  Fact 0.14: Roger Federer's previous Grand Slam title defense was at the 2008 US Open.
  Fact 0.15: Marin Čilić became the first Croatian player to reach a singles final at the Australian Open.
Sentence 1: Men 's Singles 2018 Australian Open Champion Roger Federer Runner - up Marin Čilić Final score 6 -- 2 , 6 -- 7 , 6 -- 3 , 3 -- 6 , 6 -- 1 Details Draw 128 ( 16 Q / 8 WC ) Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2017 Australian Open 2019 →
  Fact 1.0: The men's singles champion of the 2018 Australian Open was Roger Federer.
  Fact 1.1: The men's singles runner-up of the 2018 Australian Open was Marin Čilić.
  Fact 1.2: The 2018 Australian Open men's singles final score was 6-2, 6-7, 6-3, 3-6, 6-1.
  Fact 1.3: The 2018 Australian Open men's singles draw had 128 entries (16 qualifiers and 8 wild cards).
  Fact 1.4: The 2018 Australian Open men's singles had 32 seeds.
  Fact 1.5: The previous edition was the 2017 Australian Open.
  Fact 1.6: The next edition was the 2019 Australian Open.

Retrieved items:
<item 1>
2018 Australian Open – Men's Singles
With the win , Federer became the first male player to win at least six titles at two Grand Slam tournaments ( six at the Australian Open and eight at Wimbledon
) . Federer became the oldest man to win a Grand Slam singles title in the Open era since Ken Rosewall in 1972 . The time span between Federer 's first Grand
slam glory at Wimbledon and this latest , almost 15 years , is an Open era record in the men 's singles field . This was also the 10th time that Federer has
defended a Grand Slam title , with the previous time being at the 2008 US Open . Čilić became the first Croatian player to reach a singles final at the
Australian Open . Federer and Rafael Nadal were in contention for the ATP no . 1 singles ranking at the start of the tournament . Nadal retained the top ranking
by reaching the quarterfinals .
</item 1>

<item 2>
2018 Australian Open – Men's Singles
John Isner ( First round ) 17 . Nick Kyrgios ( Fourth round ) 18 . Lucas Pouille ( First round ) 19 . Tomáš Berdych ( Quarterfinals ) 20 . Roberto Bautista Agut
( First round ) 21 . Albert Ramos - Viñolas ( Third round ) 22 . Milos Raonic ( First round ) 23 . Gilles Müller ( Third round ) 24 . Diego Schwartzman ( Fourth
round ) 25 . Fabio Fognini ( Fourth round ) 26 . Adrian Mannarino ( Third round ) 27 . Philipp Kohlschreiber ( First round ) 28 . Damir Džumhur ( Third round )
29 . Richard Gasquet ( Third round ) 30 . Andrey Rublev ( Third round ) 31 . Pablo Cuevas ( Second round ) 32 . Mischa Zverev ( First round , retired ) Click on
the seed number of a player to go to their draw section . Qualifying ( edit ) Main article : 2018 Australian Open
</item 2>

<item 3>
2018 Australian Open – Men's Singles
1970 1971 1972 1973 1976 1977 Jan Dec 1978 1979 1980 1981 1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995 1997 1998 1999 2000 2001 2002 2003 2005
2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Women 's singles 1969 1970 1971 1972 1973 1976 1977 Jan Dec 1978 1979 1980 1981 1982 1984 1985 1986
1988 1989 1990 1991 1992 1993 1994 1995 1997 1998 1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012
</item 3>

<item 4>
2018 Australian Open – Men's Singles
29 January 2018 . Retrieved 7 February 2018 . Jump up ^ `` Roger Federer beats Marin Cilic to win Australian Open 2018 men 's singles final -- as it happened ''
. Guardian . 28 January 2018 . Retrieved 7 February 2018 . Jump up ^ `` From Milan To Melbourne , Chung Keeps Surging '' . atpworldtour.com. 24 January 2018 .
Retrieved 24 January 2018 . Jump up ^ Ryan , Peter ( 2018 - 01 - 23 ) . `` Hyeon Chung takes South Korean tennis to the world '' . The Sydney Morning Herald .
Retrieved 2018 - 01 - 24 . Jump up ^ `` Five takeaways from Hyeon Chung 's Aussie Open win over Novak Djokovic '' . Tennis.com. 22 January 2018 . Retrieved 23
January 2018 . Australian Open ( Open Era ) singles drawsheets Men 's singles 1969 1970 1971 1972 1973 1976 1977 Jan
</item 4>

<item 5>
2018 Australian Open – Men's Singles
A Dolgopolov 7 6 6 A Dolgopolov 7 PR A Haider - Maurer 6 A Dolgopolov 7 6 6 M Ebden 6 6 6 M Ebden 6 16 J Isner 6 Section 2 ( edit ) First Round Second Round
Third Round Fourth Round 10 P Carreño Busta 7 7 6 WC J Kubler 5 6 5 10 P Carreño Busta 6 G Simon 7 6 6 G Simon 0 M Copil 5 10 P Carreño Busta 7 7 7 Q S Caruso 7
6 5 23 G Müller 6 6 5 5 M Jaziri 6 6 7 6 M Jaziri 5 7 6 F Delbonis 5 23 G Müller 7 6 6 6 23 G Müller 7 6 6 10 P Carreño Busta 7 6 6 31 P Cuevas 7 6 7 6 M Čilić
6
</item 5>

<item 6>
2018 Australian Open – Men's Singles
Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 6>

<item 7>
2018 Australian Open – Men's Singles
6 6 WC T Smyczek 6 6 6 6 21 A Ramos Viñolas WC A Popyrin 7 WC T Smyczek 6 J Donaldson 21 A Ramos Viñolas 6 6 7 21 A Ramos Viñolas 6 6 6 14 N Djokovic 6 5 6 32 M
Zverev H Chung 7 7 7 H Chung 6 H Chung 7 6 6 WC T Kokkinakis 7 6 D Medvedev 6 D Medvedev 6 6 7 6 H Chung 5 7 6 6 M Kukushkin A Zverev 7 6 6 0 P Gojowczyk 6 6 6
P Gojowczyk 6 T Fabbiano 6 5 A Zverev 6 6 6 A Zverev 6 7 7 Section 7 ( edit ) First Round Second Round Third Round Fourth Round 7 D Goffin 6 6 6 6 Q M Bachinger
7 7 D
</item 7>

<item 8>
2018 Australian Open – Men's Singles
Nadal retained the top ranking by reaching the quarterfinals . This was the first time since the 2008 Wimbledon Championships that two unseeded players ( Chung
Hyeon and Kyle Edmund ) reached the semifinals of the men 's singles event at a Grand Slam tournament , and the first time at the Australian Open since 1999 .
Chung became the first South Korean player to reach the quarterfinals and semifinals of a Grand Slam event . Djokovic 's fourth - round loss to Chung was his
first straight - sets loss at the Australian Open since 2007 . Contents ( hide ) 1 Seeds 2 Qualifying 3 Wildcards 4 Draw 4.1 Key 4.2 Finals 4.3 Top half 4.3. 1
Section 1 4.3. 2 Section 2 4.3. 3 Section 3 4.3. 4 Section 4 4.4 Bottom half 4.4. 1 Section 5 4.4. 2 Section 6 4.4. 3 Section 7 4.4.
</item 8>

<item 9>
2018 Australian Open – Men's Singles
2003 ) Andre Agassi ( 2004 ) Roger Federer ( 2005 ) Marat Safin ( 2006 ) Roger Federer ( 2007 ) Roger Federer ( 2008 ) Novak Djokovic ( 2009 ) Rafael Nadal (
2010 ) Roger Federer ( 2011 ) Novak Djokovic ( 2012 ) Novak Djokovic ( 2013 ) Novak Djokovic ( 2014 ) Stanislas Wawrinka ( 2015 ) Novak Djokovic ( 2016 ) Novak
Djokovic ( 2017 ) Roger Federer ( 2018 ) Roger Federer 2018 ATP World Tour `` 2017 2019 '' Grand Slam events Australian Open ( S , D , X ) French Open ( S , D ,
X ) Wimbledon ( S , D , X ) US Open ( S , D , X ) ATP World Tour Masters 1000 Indian Wells ( S , D ) Miami ( S , D ) Monte Carlo ( S , D ) Madrid ( S , D ) Rome
( S , D ) Montreal ( S , D ) Cincinnati ( S ,
</item 9>

<item 10>
2018 Australian Open – Men's Singles
Goffin 6 6 6 6 Q M Bachinger 7 7 D Goffin 6 6 6 J Benneteau 6 7 6 6 J Benneteau 7 6 7 T Daniel 7 6 J Benneteau 6 6 E Donskoy 6 6 6 25 F Fognini 6 6 6 F Mayer E
Donskoy 6 H Zeballos 5 25 F Fognini 6 6 6 25 F Fognini 6 6 7 25 F Fognini 19 T Berdych 6 6 6 19 T Berdych 6 6 6 WC A de Minaur 6 0 19 T Berdych 6 6 6 G García
López 6 6 6 6 G García López 6 B Paire 0 7 19 T Berdych 6 6 6 K Khachanov 7 7 6 12 JM del Potro LL P Polansky 6 6 K
</item 10>

<item 11>
2018 Australian Open – Men's Singles
2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Australian Open men 's singles drawsheets Pre-Open era 1905 1906 1907 1908 1909 1910 1911 1912 1913
1914 1915 1916 -- 1918 ( WWI ) 1919 1920 1921 1922 1923 1924 1925 1926 1927 1928 1929 1930 1931 1932 1933 1934 1935 1936 1937 1938 1939 1940 1941 -- 1945 ( WWII
) 1946 1947 1948 1949 1950 1951 1952 1953 1954 1955 1956 1957 1958 1959 1960 1961 1962 1963 1964 1965 1966 1967 1968 Open era 1969 1970
</item 11>

<item 12>
2018 Australian Open – Men's Singles
1965 1966 1967 1968 Open era 1969 1970 1971 1972 1973 1976 1977 1977 1978 1979 1980 1981 1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995 1997 1998
1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Australian Open men 's singles champions ( 1969 ) Rod Laver ( 1970 )
Arthur Ashe ( 1971 ) Ken Rosewall ( 1972 ) Ken Rosewall ( 1973 ) John Newcombe ( 1974 ) Jimmy Connors ( 1975 ) John Newcombe ( 1976 ) Mark Edmondson ( 1977 (
Jan ) ) Roscoe Tanner ( 1977 ( Dec ) ) Vitas Gerulaitis (
</item 12>

<item 13>
2018 Australian Open – Men's Singles
30 A Rublev 6 Q Y Bhambri 6 M Baghdatis 7 D Ferrer 5 7 7 30 A Rublev 6 6 6 6 30 A Rublev 7 6 6 6 6 G Dimitrov 7 7 7 17 N Kyrgios 6 6 6 17 N Kyrgios 6 6 6 6 R
Dutra Silva 17 N Kyrgios 7 6 7 V Troicki 6 6 6 6 V Troicki 5 6 WC A Bolt 7 6 17 N Kyrgios 7 7 7 S Tsitsipas 6 15 J-W Tsonga 6 6 6 6 D Shapovalov 6 6 7 D
Shapovalov 6 6 6 5 Q K King 15 J-W Tsonga 6 7 7 15 J-W Tsonga 6 6 6 Section 4 ( edit ) First Round Second Round Third Round Fourth Round 11 K Anderson 7 6 K
Edmund 6
</item 13>

<item 14>
2018 Australian Open – Men's Singles
2018 Australian Open -- men 's singles - wikipedia 2018 Australian Open -- men 's singles Jump to : navigation , search Men 's Singles 2018 Australian Open
Champion Roger Federer Runner - up Marin Čilić Final score 6 -- 2 , 6 -- 7 , 6 -- 3 , 3 -- 6 , 6 -- 1 Details Draw 128 ( 16 Q / 8 WC ) Seeds 32 Events Singles
men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2017 Australian Open 2019
→ Main article : 2018 Australian Open Roger Federer was the defending champion and successfully defended his title , defeating Marin Čilić in the final , 6 -- 2
, 6 -- 7 , 6 -- 3 , 3 -- 6 , 6 -- 1 . It was Federer 's 20th Grand Slam singles title and record - equalling sixth Australian Open men 's singles title ( tied
with Roy Emerson and Novak Djokovic ) .
</item 14>

<item 15>
2018 Australian Open – Men's Singles
2 Section 6 4.4. 3 Section 7 4.4. 4 Section 8 5 References Seeds ( edit ) 01 . Rafael Nadal ( Quarterfinals , retired ) 02 . Roger Federer ( Champion ) 03 .
Grigor Dimitrov ( Quarterfinals ) 04 . Alexander Zverev ( Third round ) 05 . Dominic Thiem ( Fourth round ) 06 . Marin Čilić ( Final ) 07 . David Goffin (
Second round ) 08 . Jack Sock ( First round ) 09 . Stan Wawrinka ( Second round ) 10 . Pablo Carreño Busta ( Fourth round ) 11 . Kevin Anderson ( First round )
12 . Juan Martín del Potro ( Third round ) 13 . Sam Querrey ( Second round ) 14 . Novak Djokovic ( Fourth round ) 15 . Jo - Wilfried Tsonga ( Third round ) 16 .
John Isner ( First round ) 17 .
</item 15>

<item 16>
2018 Australian Open – Men's Singles
Milan Retrieved from `` https://en.wikipedia.org/w/index.php?title=2018_Australian_Open_ -- _Men % 27s_Singles&oldid = 833748370 '' Categories : 2018 Australian
Open Australian Open ( tennis ) by year -- Men 's Singles 2018 ATP World Tour Hidden categories : Pages using div col without cols and colwidth parameters Pages
using Columns - list with deprecated parameters Talk Contents About Wikipedia Català Čeština Dansk Deutsch Español Français Italiano Magyar Nederlands 日本 語
Norsk Polski Русский Slovenščina Српски / srpski Suomi Türkçe Українська Tiếng Việt 中文 11 more Edit links This page was last edited on 2 April 2018 , at 06 : 44
. Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of
Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc.
</item 16>

<item 17>
2018 Australian Open – Men's Singles
5 29 R Gasquet 6 6 6 Q L Sonego 6 7 6 7 Q L Sonego R Haase 5 7 5 29 R Gasquet 5 WC S-w Kwon R Federer 6 7 6 J-L Struff 6 6 6 J-L Struff 6 A Bedene R Federer 6 6
7 R Federer 6 6 6 References ( edit ) General Draw Specific Jump up ^ `` Roger Federer wins sixth Australian Open and 20th Grand Slam title '' . BBC Sport. 28
January 2018 . Retrieved 7 February 2018 . Jump up ^ `` Federer wins record 20th Grand Slam title with five - set win over Cilic '' . tennis.com. 28 January
2018 . Retrieved 28 January 2018 . Jump up ^ `` Roger Federer wins Australian Open and 20th major after beating Marin Cilic '' . CNN.com. 29 January 2018 .
Retrieved 7 February 2018 .
</item 17>

<item 18>
2018 Australian Open – Men's Singles
) ) Roscoe Tanner ( 1977 ( Dec ) ) Vitas Gerulaitis ( 1978 ) Guillermo Vilas ( 1979 ) Guillermo Vilas ( 1980 ) Brian Teacher ( 1981 ) Johan Kriek ( 1982 ) Johan
Kriek ( 1983 ) Mats Wilander ( 1984 ) Mats Wilander ( 1985 ) Stefan Edberg ( 1986 ) Not Held ( 1987 ) Stefan Edberg ( 1988 ) Mats Wilander ( 1989 ) Ivan Lendl (
1990 ) Ivan Lendl ( 1991 ) Boris Becker ( 1992 ) Jim Courier ( 1993 ) Jim Courier ( 1994 ) Pete Sampras ( 1995 ) Andre Agassi ( 1996 ) Boris Becker ( 1997 )
Pete Sampras ( 1998 ) Petr Korda ( 1999 ) Yevgeny Kafelnikov ( 2000 ) Andre Agassi ( 2001 ) Andre Agassi ( 2002 ) Thomas Johansson ( 2003 ) Andre Agassi ( 2004
) Roger Federer ( 2005 )
</item 18>

<item 19>
2018 Australian Open – Men's Singles
6 5 D Thiem 6 6 7 20 R Bautista Agut 5 5 T Sandgren 6 7 6 6 F Verdasco 6 7 7 F Verdasco 6 6 6 C-M Stebe 0 M Marterer 6 7 6 M Marterer 6 6 6 M Marterer 7 5 6 J
Chardy 6 T Sandgren 5 6 7 7 T Sandgren 6 7 6 T Sandgren 6 6 6 PR R Berankis 6 6 9 S Wawrinka 9 S Wawrinka 6 6 7 Section 6 ( edit ) First Round Second Round
Third Round Fourth Round 14 N Djokovic 6 6 6 D Young 14 N Djokovic 6 6 6 G Monfils 6 7 6 G Monfils 6 Q J Munar 6 14 N Djokovic 6 6 6 WC T Smyczek 6 6 6 6 21 A
</item 19>

<item 20>
2018 Australian Open – Men's Singles
D ) Rome ( S , D ) Montreal ( S , D ) Cincinnati ( S , D ) Shanghai ( S , D ) Paris ( S , D ) ATP World Tour 500 series Rotterdam ( S , D ) Rio de Janeiro ( S ,
D ) Dubai ( S , D ) Acapulco ( S , D ) Barcelona ( S , D ) London ( S , D ) Halle ( S , D ) Hamburg ( S , D ) Washington D.C. ( S , D ) Beijing ( S , D ) Tokyo
( S , D ) Vienna ( S , D ) Basel ( S , D ) ATP World Tour 250 series Brisbane ( S , D ) Doha ( S , D ) Pune ( S , D ) Auckland ( S , D ) Sydney ( S , D )
Montpellier ( S , D ) Sofia ( S , D ) Quito ( S , D ) Buenos Aires ( S , D ) Uniondale ( S , D ) Delray Beach ( S , D ) Marseille ( S , D ) São Paulo ( S , D )
Houston ( S , D ) Marrakesh ( S , D ) Budapest ( S , D ) Estoril ( S ,
</item 20>
=== END ITEM id=2b862fd9f43f32be ===

=== ITEM id=a2ef2d9a764e1a7a ===
Gold sentences and facts:
Sentence 0:  "Pinus" is the sole genus in the subfamily Pinoideae.
  Fact 0.0: Pinus is the sole genus in the subfamily Pinoideae.
Sentence 1:  The Plant List compiled by the Royal Botanic Gardens, Kew and Missouri Botanical Garden accepts 126 species names of pines as current, together with 35 unresolved species and many more synonyms.
  Fact 1.0: The Plant List was compiled by the Royal Botanic Gardens, Kew and the Missouri Botanical Garden.
  Fact 1.1: The Plant List accepts 126 species names of pines as current.
  Fact 1.2: The Plant List includes 35 unresolved species of pines.
  Fact 1.3: The Plant List includes many more synonyms.
Sentence 2:  It is sometimes considered to have only two species, "B. monosperma" and "B. superba", or is expanded to include four or five species.
  Fact 2.0: The genus is sometimes considered to have only two species, B. monosperma and B. superba.
  Fact 2.1: The genus is sometimes expanded to include four or five species.

Retrieved items:
<item 1>
Lepidozamia comprises two Australian rainforest cycads (2n=18). Orange Field, a Sri Lankan tea factory founded in 1950, makes about 500,000 kg of black tea
annually for Middle Eastern and CIS markets, sourcing from 750 smallholders. Lithocarpus has 334 accepted East/Southeast Asian species; three Java endemics
listed here are endangered, while L. glaber occurs in Japan, China and Taiwan. Oaks (Querc
</item 1>

<item 2>
Butea
Butea is a genus of flowering plants belonging to the pea family, Fabaceae.

 It is sometimes considered to have only two species, "B. monosperma" and "B. superba", or is expanded to include four or five species.
</item 2>

<item 3>
Lithocarpus
Lithocarpus is a genus in the beech family Fagaceae, differing from "Quercus" in the erect spikes of insect-pollinated male flowers and the short styles with
punctate stigmas on the female flowers.

 The World Checklist (see link below) accepts 334 species, though some other texts suggest as few as 100 species.

 About 100 Asian species of the genus were formerly treated in the genus "Pasania".

 All are native to east and southeast Asia.

 These Asian species do not have a well-known English vernacular name, though the generic term stone oak has been proposed.
</item 3>

<item 4>
Nepenthes is a genus of roughly 150 Old World tropical pitcher-plant species, richest in Borneo, Sumatra, and the Philippines; monkeys sometimes drink rainwater
from its pitchers. Bornean N. boschiana (with N. borneensis a synonym) is allied to N. faizaliana; N. chaniana has long white hairs and pale cylindrical
pitchers. N. × kinabaluensis, a cross of N. rajah and N. vil
</item 4>

<item 5>
Pine
A pine is any conifer in the genus Pinus, , of the family Pinaceae.

 "Pinus" is the sole genus in the subfamily Pinoideae.

 The Plant List compiled by the Royal Botanic Gardens, Kew and Missouri Botanical Garden accepts 126 species names of pines as current, together with 35
unresolved species and many more synonyms.
</item 5>

<item 6>
Eucryphia: seven mostly evergreen South American/Australian trees; classified in Cunoniaceae. Bothriochloa ischaemum: widespread grass; var. songarica invasive
in Texas. Eriogonum buckwheats: genus diverse across North America; E. heracleoides inhabits western U.S.; E. diclinum forms low mats on serpentine soils; E.
crosbyae occurs in Oregon/Nevada.
</item 6>

<item 7>
Hydrangea
Hydrangea ( ; common names hydrangea or hortensia) is a genus of 70–75 species of flowering plants native to southern and eastern Asia (China, Japan, Korea, the
Himalayas, and Indonesia) and the Americas.

 By far the greatest species diversity is in eastern Asia, notably China, Japan, and Korea.

 Most are shrubs 1 to 3 meters tall, but some are small trees, and others lianas reaching up to 30 m by climbing up trees.

 They can be either deciduous or evergreen, though the widely cultivated temperate species are all deciduous.
</item 7>

<item 8>
Myrsine
Myrsine is a genus of flowering plants in the family Primulaceae.

 It was formerly placed in the family Myrsinaceae before this was merged into the Primulaceae.

 It is found nearly worldwide, primarily in tropical and subtropical areas.

 It contains about 200 species, including several notable radiations, such as the matipo of New Zealand and the kōlea of Hawaiʻ i (the New Zealand "black
matipo", "Pittosporum tenuifolium", is not related to "Myrsine").

 In the United States, members of this genus are known as colicwood.

 Some species, especially "M. africana", are grown as ornamental shrubs.
</item 8>

<item 9>
A botanical survey covers African Huernia, whose carrion-scented flowers attract flies; Asian water vegetable Oenanthe javanica; and many plant genera,
families, and species, with California botanist Samuel Parish commemorated in plant names. Nepenthes comprises about 150 Old World tropical pitcher plants,
especially diverse in Borneo, Sumatra, and the Philippines; monkeys drink pitcher rainwater, and several Bornean species and hybrids are noted. Other highlights
include a
</item 9>

<item 10>
Nepenthes
Nepenthes ( ), also known as tropical pitcher plants, is a genus of carnivorous plants in the monotypic family Nepenthaceae.

 The genus comprises roughly 150 species, and numerous natural and many cultivated hybrids.

 They are mostly liana-forming plants of the Old World tropics, ranging from South China, Indonesia, Malaysia and the Philippines; westward to Madagascar (two
species) and the Seychelles (one); southward to Australia (three) and New Caledonia (one); and northward to India (one) and Sri Lanka (one).

 The greatest diversity occurs on Borneo, Sumatra, and the Philippines, with many endemic species.

 Many are plants of hot, humid, lowland areas, but the majority are tropical montane plants, receiving warm days but cool to cold, humid nights year round.

 A few are considered tropical alpine, with cool days and nights near freezing.

 The name "monkey cups" refers to the fact that monkeys have been observed drinking rainwater from these plants.
</item 10>

<item 11>
Leycesteria formosa
Leycesteria formosa (Himalayan honeysuckle, flowering nutmeg, Himalaya nutmeg or pheasant berry) is a deciduous shrub in the family Caprifoliaceae, native to
the Himalaya and southwestern China.

 It is considered a noxious invasive species in Australia, New Zealand, the neighboring islands of Micronesia, and some other places.
</item 11>

<item 12>
Huernia is an African stem-succulent genus whose carrion-scented flowers attract flies. The Asian emerald ash borer devastates ash trees abroad. Oenanthe
javanica is an Asian water vegetable. California botanist Samuel Parish is commemorated by many plant names. Ardisia, Myrsine and Rapanea are Primulaceae
genera; Broughtonia is Caribbean orchids; Stephanocereus Brazilian cacti; Bognera a rare
</item 12>

<item 13>
Genoplesium
Genoplesium commonly known as midge orchids, is a genus of about 50 species of flowering plants in the orchid family, Orchidaceae and is found in Australia, New
Zealand and New Caledonia.

 Midge orchids are terrestrial herbs with a single leaf at the base of the plant.

 They are similar to orchids in the genus "Prasophyllum" in that plants without flowers have a hollow, onion-like leaf.

 The flowers are small but often scented and attractive to their insect pollinators.

 There is disagreement about which species belong to this genus and some taxonomists suggest that most belong in the genus "Corunastylis".
</item 13>

<item 14>
Deutzia
Deutzia ( or ) is a genus of about 60 species of flowering plants in the family Hydrangeaceae, native to eastern and central Asia (from the Himalayas east to
Japan and the Philippines), and Central America and also Europe.

 By far the highest species diversity is in China, where 50 species occur.
</item 14>

<item 15>
An encyclopedia-style collection covers deer and other wildlife, noting habitats, ranges, traits, and conservation status: Sri Lankan sambar are exceptionally
large; moose are solitary northern browsers; several Asian deer are threatened, while Indian muntjac is least concern. It also mentions the Calypso
fish-identification database, wild boar, and black bull. Other entries describe the Umba River and Babati; Ovambo, Oku, and Ewe peoples; Hawaiian muumuus
</item 15>

<item 16>
Thonningia
Thonningia is a monotypic genus of flowering plants in the family Balanophoraceae containing the single species Thonningia sanguinea.

 It is distributed throughout much of southern and western Africa, particularly the tropical regions.

 Common names for the plant include ground pineapple.

 A familiar plant to humans, it has an extremely long list of common names in many African languages.

 Many names are inspired by the resemblance of the plant's inflorescence to a pineapple or palm tree.

 Some of the names can be translated as pineapple of the bush (from Anyi), duiker's kolanut (from Igala), and crown of the ground (from Yoruba).
</item 16>

<item 17>
Broughtonia
Broughtonia is a genus of orchids (family Orchidaceae) native to the Bahamas and the Greater Antilles.

 The genus is abbreviated Bro in trade journals.
</item 17>

<item 18>
Pterostyrax
Pterostyrax, the epaulette tree, is a small genus of four species of deciduous large shrubs or small trees in the family Styracaceae, native to eastern Asia in
China and Japan.

 They grow 4 - tall, with alternate, simple ovate leaves 6 - long and 4 - broad.

 The flowers are white, produced in dense panicles 8 - long.

 The fruit is an oblong dry drupe, with longitudinal ribs or narrow wings (the wings are absent in the related genus "Styrax", whence the name "Pterostyrax",
"winged styrax").
</item 18>

<item 19>
The text covers several flowering plants. Pterostyrax is a four-species East Asian genus of deciduous shrubs and small trees; P. hispidus grows to 15 m and
bears fragrant white summer flowers. Styrax comprises about 130 shrubs and trees, mostly from Asia; its resin, benzoin, is used in perfume, incense, flavoring,
and medicine. Listed Styrax species are native to Malaysia, Singapore, Vietnam, and Peru;
</item 19>

<item 20>
An encyclopedia-style collection spans plant biology, ecology, wildlife, food, and culture. It covers herbicides (imazapyr and HPPD inhibitors), plant defenses
and diversity, Huernia’s fly-attracting flowers, Oenanthe javanica, and Nepenthes pitcher plants, especially in Southeast Asia. Wildlife entries include
butterflies, birds, ticks, and deer, from large Sri Lankan sambar to threatened Asian species. Other topics include global and regional restaurants, hot sauces
</item 20>
=== END ITEM id=a2ef2d9a764e1a7a ===

=== ITEM id=0f9f9e0ec88888d8 ===
Gold sentences and facts:
Sentence 0: Karen Joy Fowler (born February 7, 1950) is an American author of science fiction, fantasy, and literary fiction.
  Fact 0.0: Karen Joy Fowler was born on February 7, 1950.
  Fact 0.1: Karen Joy Fowler is American.
  Fact 0.2: Karen Joy Fowler is an author of science fiction.
  Fact 0.3: Karen Joy Fowler is an author of fantasy.
  Fact 0.4: Karen Joy Fowler is an author of literary fiction.
Sentence 1: Charles Bruce Chatwin (13 May 194018 January 1989) was an English travel writer, novelist, and journalist.
  Fact 1.0: Charles Bruce Chatwin was born on 13 May 1940.
  Fact 1.1: Charles Bruce Chatwin died on 18 January 1989.
  Fact 1.2: Charles Bruce Chatwin was English.
  Fact 1.3: Charles Bruce Chatwin was a travel writer.
  Fact 1.4: Charles Bruce Chatwin was a novelist.
  Fact 1.5: Charles Bruce Chatwin was a journalist.

Retrieved items:
<item 1>
We Are All Completely Beside Ourselves
We Are All Completely Beside Ourselves is a 2013 novel by the American writer Karen Joy Fowler.

 The novel won the 2014 PEN/Faulkner Award for Fiction<ref name="The Guardian - 3 April 2014 - Karen Joy Fowler wins PEN/Faulkner award for fiction"> </ref> and
was also short-listed for the 2014 Man Booker Prize.
</item 1>

<item 2>
Clinton Walker
Clinton Walker (born 1957) is an Australian writer, best known for his works on popular music but with a broader interest in social and cultural history and
theory.

 Sydney's "Sun-Herald" has called him "our best chronicler of Australian grass-roots culture."

 He has always been ahead of the curve.

 As "Rhythms" magazine said in 2015, "Like many of Walker’s projects, "Buried Country" was at least a decade ahead of its time," and as such he is remarkable as
a critic who has exerted a pro-active impact on Australian music and its development; groundbreaking books like "Inner City Sound" (1981) and "Buried Country"
(2000) especially have informed and inspired successive generations of musicians.

 Similarly, while he found best-selling success as Bon Scott's biographer, Walker's non-music books like "Football Life" (1998) and "Golden Miles" (2005) have
innovatively offered an appreciation of subjects hitherto hardly deemed worthy of serious consideration.
</item 2>

<item 3>
Lois McMaster Bujold
Lois McMaster Bujold ( ; born November 2, 1949) is an American speculative fiction writer.

 She is one of the most acclaimed writers in her field, having won the Hugo Award for best novel four times, matching Robert A. Heinlein's record, not counting
his Retro Hugo.

 Her novella "The Mountains of Mourning" won both the Hugo Award and Nebula Award.

 In the fantasy genre, "The Curse of Chalion" won the Mythopoeic Award for Adult Literature and was nominated for the 2002 World Fantasy Award for best novel,
and both her fourth Hugo Award and second Nebula Award were for "Paladin of Souls".

 In 2011 she was awarded the Skylark Award.

 In 2013 she was awarded the Forry Award.

 In 2017 she won a Hugo Award for Best Series, for the Vorkosigan Saga.
</item 3>

<item 4>
Always (short story)
"Always" is a science fiction short story written by Karen Joy Fowler.

 Originally published in the April/May 2007 issue of "Asimov's Science Fiction", it won the 2007 Nebula Award for Best Short Story.

 It is collected in Fowler's "What I Didn't See".
</item 4>

<item 5>
Bruce Chatwin
Charles Bruce Chatwin (13 May 194018 January 1989) was an English travel writer, novelist, and journalist.

 His first book, "In Patagonia" (1977), established Chatwin as a travel writer, although he considered himself instead a storyteller, interested in bringing to
light unusual tales.

 He won the James Tait Black Memorial Prize for his novel "On the Black Hill" (1982) and his novel "Utz" (1988) was shortlisted for the Man Booker Prize.

 In 2008 "The Times" named Chatwin #46 on their list of "50 Greatest British Writers Since 1945."
</item 5>

<item 6>
William Gibson
William Ford Gibson (born March 17, 1948) is an American-Canadian speculative fiction writer and essayist widely credited with pioneering the science fiction
subgenre known as cyberpunk.

 Beginning his writing career in the late 1970s, his early works were noir, near-future stories that explored the effects of technology, cybernetics, and
computer networks on humans—a "combination of lowlife and high tech"—and helped to create an iconography for the information age before the ubiquity of the
Internet in the 1990s.

 Gibson notably coined the term "cyberspace" in his short story "Burning Chrome" (1982) and later popularized the concept in his acclaimed debut novel
"Neuromancer" (1984).

 These early works have been credited with "renovating" science fiction literature after it had fallen largely into insignificance in the 1970s.
</item 6>

<item 7>
Penelope Fitzgerald
Penelope Fitzgerald (17 December 1916 – 28 April 2000) was an English Booker Prize-winning novelist, poet, essayist and biographer.

 In 2008, "The Times" included her in a list of "the 50 greatest British writers since 1945".

 In 2012, "The Observer" named her final novel, "The Blue Flower" one of "the ten best historical novels".
</item 7>

<item 8>
Louisa Adams
Louisa Catherine Johnson Adams (February 12, 1775 – May 15, 1852), wife of John Quincy Adams, was First Lady of the United States from 1825 to 1829.

 The daughter of the American Consul in London, she was the first First Lady to be born outside the United States, or outside areas that were later to become
part of the United States, such as the Thirteen Colonies – a distinction that would not be replicated until 192 years later by Melania Trump.
</item 8>

<item 9>
Billy Kahora
Billy Kahora is a Kenyan writer and editor based in Nairobi.

 He was commended by the 2007 Caine Prize judges for his story "Treadmill Love".

 His stories "Urban Zoning" and "Gorilla’s Apprentice" were shortlisted for the prize in 2012 and 2014, respectively.

 He has written the non-fiction novella "The True Story of David Munyakei" the screenplay for "Soul Boy" and co-wrote "Nairobi Half Life".

 As Managing Editor of Kwani Trust, Kahora has edited seven issues of the "Kwani?

" journal.

 He is a contributing editor to the "Chimurenga Chronic".
</item 9>

<item 10>
The Jane Austen Book Club
The Jane Austen Book Club is a 2004 novel by American author Karen Joy Fowler.

 The story, which takes place near Sacramento, California, centers on a book club consisting of five women and one man who meet once a month to discuss Jane
Austen's six novels.

 It was a critical success and became a national bestseller.
</item 10>

<item 11>
Mollie Gillen
Mollie Gillen (née Woolnough; 1908–2009) was an Australian historian, researcher, writer and novelist.

 Her work on the First Fleet, in "The search for John Small," "First Fleeter" and The Founders of Australia: A Biographical Dictionary of the First Fleet,
explored the idea that many of the founding families of Australia were descended from the convict population, rather than those sent to guard them.

 Gillen's article Maud Montgomery: The Girl Who Wrote Green Gables instigated a new era in scholarship on Lucy Maud Montgomery.
</item 11>

<item 12>
Karen Joy Fowler
Karen Joy Fowler (born February 7, 1950) is an American author of science fiction, fantasy, and literary fiction.

 Her work often centers on the nineteenth century, the lives of women, and alienation.
</item 12>

<item 13>
Timeline of Mary Wollstonecraft
The lifetime of British writer, philosopher, and feminist Mary Wollstonecraft (1759–1797) encompassed most of the second half of the eighteenth century, a time
of great political and social upheaval throughout Europe and America: political reform movements in Britain gained strength, the American colonists successfully
rebelled, and the French revolution erupted.

 Wollstonecraft experienced only the headiest of these days, not living to see the end of the democratic revolution when Napoleon crowned himself emperor.

 Although Britain was still revelling in its mid-century imperial conquests and its triumph in the Seven Years' War, it was the French revolution that defined
Wollstonecraft's generation.

 As poet Robert Southey later wrote: "few persons but those who have lived in it can conceive or comprehend what the memory of the French Revolution was, nor
what a visionary world seemed to open upon those who were just entering it.

 Old things seemed passing away, and nothing was dreamt of but the regeneration of the human race."
</item 13>

<item 14>
Maurice Browne
Maurice Browne (12 February 1881 – 21 January 1955), born in Reading, England, was best known as a theater producer in the United States and the UK.

 The Cambridge-educated Browne was also a poet, actor, and theater director.

 He has been credited, along with his then-wife Ellen Van Volkenburg, with being the founder of the Little Theatre Movement in America through his work with the
Chicago Little Theatre.

 Browne and Van Volkenburg went on to found the department of drama at the Cornish School in Seattle in 1918, now Cornish College of the Arts.

 Browne's greatest triumph came in 1929 when he produced "Journey's End", by R. C. Sherriff in London.
</item 14>

<item 15>
The Jane Austen Book Club (film)
The Jane Austen Book Club is a 2007 American romantic drama film written and directed by Robin Swicord.

 The screenplay, adapted from the 2004 novel of the same name by Karen Joy Fowler, focuses on a book club formed specifically to discuss the six novels written
by Jane Austen.

 As they delve into Austen's literature, the club members find themselves dealing with life experiences that parallel the themes of the books they are reading.
</item 15>

<item 16>
Alice R. Ballard
Alice R. Ballard.

 (born June 16, 1945, Florence, South Carolina) is an American ceramicist based in Greenville, South Carolina.

 Much of her work is characterized by the organic earthenware forms of closed containers, pinch pots, platters, pods, teapots, totems, small work, vessels and a
series she refers to as her white work.

 Much of her work is finished with terra sigillata.

 Alice considers her art to be “a reflection of [her] relationship with natural forms.

 It is often the metamorphosis of Nature's forms, as they change from season to season, that attracts her to that universal world in which differing life forms
share similar qualities."

 Her aesthetic heavily references the mother/child/germination metaphor and also explores the more evocative realm of wonder and awe.
</item 16>

<item 17>
First North Americans
First North Americans are a series of historical fiction novels published by Tor and written by husband and wife co-authors W. Michael Gear & Kathleen O'Neal
Gear.

 The series, which began with 1990's "People of the Wolf", explores various civilizations and cultures in prehistoric North America.

 It is comparable to Jean M. Auel's "Earth's Children" series, set in prehistoric Europe, but each of its books focuses on a different time period, location,
and set of characters.

 The first four novels form a coherent, more or less linear narrative, from the initial migration of Siberian peoples into what is now Canada and Alaska (People
of the Wolf) through the florescence of the Mississippian semi-urban mound-building culture, considered the "high-water mark" of North American pre-Columbian
civilization, around 1000 AD.

 The remaining novels cover a wide variety of times and settings, in no particular order, ranging from tropical Florida in the 6th millennium BC to the Chaco
Empire of the Southwest in the 13th century AD.
</item 17>

<item 18>
Kim Warwick
Kim Warwick (born 8 April 1952) is an Australian former professional male tennis player who competed on the ATP Tour from 1970–1987 reaching the final of the
singles Australian Open in 1980.

 He defeated over 35 players ranked in the top 10 including Guillermo Vilas, Raul Ramerez, Vitas Gerulaitis, Jan Kodeš, Bob Lutz and Arthur Ashe.

 Warwick's career-high singles ranking was World No. 15, achieved in 1981.

 He won three singles titles and 26 doubles, including Australian Open 1978 (with Wojtek Fibak) and Australian Open 1980 and 1981, Roland Garros 1986 and also a
runner-up in Australian Open 1985, all of them partnering fellow countryman Mark Edmondson.

 Partnering with Evonne Goolagong, he won the French Open 1972, defeating Françoise Dürr and Jean-Claude Barclay in the final 6–2, 6–4.

 Evonne and Kim were finalists in 1972 at Wimbledon against Rosie Casals and Ilie Năstase who won 6–4, 6–4.
</item 18>

<item 19>
Keri Hulme
Keri Hulme (born 9 March 1947) is a New Zealand writer.

 Her only novel, "The Bone People", won the Booker Prize in 1985.
</item 19>

<item 20>
Christopher Guest
Christopher Haden-Guest, 5th Baron Haden-Guest (born February 5, 1948), simply known as Christopher Guest, is an English-American screenwriter, composer,
musician, director, actor, and comedian who holds dual British and American citizenship.

 Guest is most widely known in Hollywood for having written, directed and starred in his series of comedy films shot in mock-documentary (mockumentary) style.

 Many scenes and character backgrounds in Guest's films are written and directed, although actors have no rehearsal time and the ensemble improvise scenes while
filming them.

 The series of films began with "This Is Spinal Tap" (directed by Rob Reiner), and continued with "Waiting for Guffman", "Best In Show", "A Mighty Wind", "For
Your Consideration", and "Mascots".
</item 20>
=== END ITEM id=0f9f9e0ec88888d8 ===
