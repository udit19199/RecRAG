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

=== ITEM id=a1417acdfac5cb07 ===
Gold sentences and facts:
Sentence 0: Ford was involved in the Boy Scouts of America , and earned that program 's highest rank , Eagle Scout . He is the only Eagle Scout to have ascended to the U.S. Presidency .
  Fact 0.0: Ford was involved in the Boy Scouts of America.
  Fact 0.1: Ford earned the Boy Scouts of America program's highest rank, Eagle Scout.
  Fact 0.2: Ford is the only Eagle Scout to have ascended to the U.S. Presidency.

Retrieved items:
<item 1>
Gerald Ford
Morton Miller Burch Bliss R. Morton Dole Bush Smith Brock Richards Laxalt / Fahrenkopf Reagan / Fahrenkopf Atwater Yeutter Bond Barbour Nicholson Gilmore
Racicot Gillespie Mehlman Martínez Duncan Steele Priebus Romney McDaniel Presidential tickets Frémont / Dayton Lincoln / Hamlin Lincoln / Johnson Grant / Colfax
Grant / Wilson Hayes / Wheeler Garfield / Arthur Blaine / Logan Harrison / Morton Harrison / Reid McKinley / Hobart McKinley / Roosevelt Roosevelt / Fairbanks
Taft / Sherman Taft / Sherman / Butler Hughes / Fairbanks Harding / Coolidge Coolidge / Dawes Hoover / Curtis ( twice ) Landon / Knox Willkie / McNary Dewey /
Bricker Dewey / Warren Eisenhower / Nixon ( twice ) Nixon / Lodge Goldwater / Miller Nixon / Agnew ( twice ) Ford / Dole Reagan / G.H.W. Bush ( twice ) G.H.W.
Bush / Quayle ( twice ) Dole / Kemp G.W. Bush / Cheney ( twice ) McCain / Palin Romney / Ryan Trump / Pence Parties by state and territory State Alabama Alaska
Arizona Arkansas California Colorado Connecticut Delaware Florida Georgia Hawaii Idaho Illinois Indiana Iowa Kansas Kentucky Louisiana Maine Maryland
</item 1>

<item 2>
Gerald Ford
Ford was made a 33 ° Scottish Rite Mason on September 26 , 1962 . In April 1975 , Ford was elected by a unanimous vote Honorary Grand Master of the
International Supreme Council , Order of DeMolay , a position in which he served until January 1977 . Ford received the degrees of York Rite Masonry ( Chapter
and Council degrees ) in a special ceremony in the Oval Office on January 11 , 1977 , during his term as President of the United States . Honors ( edit ) Ford
honored on U.S Postage , issue of 2007 Ford received the Distinguished Eagle Scout Award in May 1970 , as well as the Silver Buffalo Award , from the Boy Scouts
of America . In 1974 , he also received the highest distinction of the Scout Association of Japan , the Golden Pheasant Award . In 1985 , he received the 1985
Old Tom Morris Award from the Golf Course Superintendents Association of America , GCSAA 's highest honor . In 1992 , the U.S. Navy Memorial Foundation awarded
Ford its Lone Sailor Award for his naval service and his subsequent government service .
</item 2>

<item 3>
President of the United States
`` George Washington 's views on political parties in America '' . The Washington Times . Retrieved July 1 , 2016 . Jump up ^ Chambers , William Nisbet ( 1963 )
. Political parties in a new Nation : the American experience , 1776 -- 1809 . New York : Oxford University Press . Jump up ^ `` Presidential and Vice
Presidential Salaries Exclusive of Perquisites '' . University of Michigan . Retrieved November 9 , 2017 . Jump up ^ Relative Value in US Dollars . Measuring
Worth . Retrieved May 30 , 2006 . Jump up ^ Dept. of Labor Inflation Calculator . Inflation Calculator . Retrieved August 10 , 2009 . Jump up ^ `` How much does
the U.S. president get paid ? '' . Howstuffworks . Retrieved July 24 , 2007 . ^ Jump up to : Salaries of Federal Officials : A Fact Sheet Archived April 26 ,
2013 , at the Wayback Machine ... United States Senate website . Retrieved August 6 , 2009 .
</item 3>

<item 4>
Gerald Ford
Bush , Peter Dominick , Robert Griffin , Thomas Kuchel , Mel Laird , Bob Mathias , George Murphy , Dick Poff , Chuck Percy , Al Quie , Charlotte Reid , Hugh
Scott , Bill Steiger , John Tower ( 1968 ) Vacant Title next held by Donald Fraser , Scoop Jackson , Mike Mansfield , John McCormack , Patsy Mink , Ed Muskie ,
Bill Proxmire Preceded by Richard Nixon Republican nominee for President of the United States 1976 Succeeded by Ronald Reagan Political offices Preceded by
Spiro Agnew Vice President of the United States 1973 -- 1974 Succeeded by Nelson Rockefeller Preceded by Richard Nixon President of the United States 1974 --
1977 Succeeded by Jimmy Carter Diplomatic posts Preceded by Valéry Giscard d'Estaing Chair of the Group of Seven 1976 Succeeded by James Callaghan Honorary
titles Preceded by Ronald Reagan Oldest living President of the United States 2004 -- 2006 Succeeded by George H.W.
</item 4>

<item 5>
Gerald Ford
I thank God for the gift of every sunrise and , even more , for all the years He has blessed me with Betty and the children ; with our extended family and the
friends of a lifetime . That includes countless Americans who , in recent months , have remembered me in their prayers . Your kindness touches me deeply . May
God bless you all and may God bless America . Ford 's age at the time of his death was 93 years and 165 days , making him the longest - lived U.S. President ,
his lifespan being 45 days longer than Ronald Reagan 's . He was the third - longest - lived Vice President , falling short only of John Nance Garner , 98 , and
Levi P. Morton , 96 . Ford also had the third - longest post-presidency ( 29 years and 11 months ) after Jimmy Carter ( 36 years , 9 months and counting ) and
Herbert Hoover ( 31 years and 7 months ) . Public image ( edit ) President George W. Bush with Ford and his wife Betty on April 23 , 2006 ; this is the last
known public photo of Gerald Ford .
</item 5>

<item 6>
Gerald Ford
An incident in 1975 , when he tripped while exiting Air Force One in Austria , was famously and repeatedly parodied by Chevy Chase , cementing Ford 's image as
a klutz . Pieces of Ford 's common Everyman image have also been attributed to Ford 's inevitable comparison to Nixon , as well as his perceived Midwestern
stodginess and self - deprecation . Civic and fraternal organizations ( edit ) Ford was a member of several civic organizations , including the Junior Chamber
of Commerce ( Jaycees ) , American Legion , AMVETS , Benevolent and Protective Order of Elks , Sons of the Revolution , and Veterans of Foreign Wars .
Freemasonry ( edit ) Ford was initiated into Freemasonry on September 30 , 1949 . He later said in 1975 , `` When I took my obligation as a master mason --
incidentally , with my three younger brothers -- I recalled the value my own father attached to that order . But I had no idea that I would ever be added to the
company of the Father of our Country and 12 other members of the order who also served as Presidents of the United States . ''
</item 6>

<item 7>
Gerald Ford
Lourie 1965 : Juan T. Trippe 1966 : Earl H. `` Red '' Blaik 1967 : Frederick L. Hovde 1968 : Chester J. LaRoche 1969 : Richard Nixon 1970 : Thomas J. Hamilton
1971 : Ronald Reagan 1972 : Gerald Ford 1973 : John Wayne 1974 : Gerald B. Zornow 1975 : David Packard 1976 : Edgar B. Speer 1977 : Louis H. Wilson 1978 :
Vincent dePaul Draddy 1979 : William P. Lawrence 1980 : Walter J. Zable 1981 : Justin W. Dart 1982 : Silver Anniversary Awards ( NCAA ) - All Honored Jim Brown
, Willie Davis , Jack Kemp , Ron Kramer , Jim Swink 1983 : Jack Kemp 1984 : John F. McGillicuddy 1985 : William I. Spencer 1986 : William H. Morton 1987 :
Charles R. Meyer 1988 : Clinton E. Frank 1989 : Paul Brown 1990 : Thomas H. Moorer 1991 : George H.W.
</item 7>

<item 8>
President of the United States
Boy Scouts of America . Retrieved November 9 , 2017 . Jump up ^ Grier , Peter ( April 25 , 2011 ) . `` The ( not so ) secret history of the White House Easter
Egg Roll '' . The Christian Science Monitor . Archived from the original on July 30 , 2012 . Retrieved July 30 , 2012 . Jump up ^ Hesse , Monica ( November 21 ,
2007 ) . `` Turkey Pardons , The Stuffing of Historic Legend '' . The Washington Post . Retrieved May 14 , 2011 . Jump up ^ Gibbs , Nancy ( November 13 , 2008 )
. `` How Presidents Pass The Torch '' . Time . Retrieved May 6 , 2011 . Jump up ^ Dorning , Mike ( January 22 , 2009 ) . `` A note from Bush starts morning in
the Oval Office '' . Chicago Tribune . Archived from the original on December 28 , 2011 . Retrieved May 6 , 2011 .
</item 8>

<item 9>
President of the United States
Kennedy ( 1961 -- 1963 ) Lyndon B. Johnson ( 1963 -- 1969 ) Richard Nixon ( 1969 -- 1974 ) Gerald Ford ( 1974 -- 1977 ) Jimmy Carter ( 1977 -- 1981 ) Ronald
Reagan ( 1981 -- 1989 ) George H.W. Bush ( 1989 -- 1993 ) Bill Clinton ( 1993 -- 2001 ) George W. Bush ( 2001 -- 2009 ) Barack Obama ( 2009 -- 2017 ) Donald
Trump ( 2017 -- present ) Presidency timelines Wilson Harding Coolidge Hoover F.D. Roosevelt Truman Eisenhower Kennedy L.B. Johnson Nixon Ford Carter Reagan
G.H.W. Bush Clinton G.W. Bush Obama Trump Book Category Chief executives of the United States Federal President of the United States State governors ( current
list ) Alabama Alaska Arizona Arkansas California list Colorado Connecticut Delaware Florida Georgia Hawaii list Idaho Illinois list Indiana list Iowa list
Kansas Kentucky list Louisiana Maine list Maryland list Massachusetts Michigan list Minnesota list Mississippi Missouri Montana Nebraska list Nevada New
Hampshire list New Jersey list New Mexico list New York list North Carolina list North Dakota list Ohio Oklahoma list Oregon
</item 9>

<item 10>
President of the United States
Harry S. Truman , president when this term limit came into force , was exempted from its limitations , and briefly sought a second full term -- to which he
would have otherwise inelegible for election to , as he had been president for more than two years of Roosevelt 's fourth term -- before he withdrew from the
1952 election . Since the amendment 's adoption , five presidents have served two full terms : Dwight D. Eisenhower , Ronald Reagan , Bill Clinton , George W.
Bush , and Barack Obama . Both Jimmy Carter and George H.W. Bush sought a second term , but were defeated . Richard Nixon was elected to a second term , but
resigned before completing it . Lyndon B. Johnson , having held the presidency for one full term in addition to only 14 months of John F. Kennedy 's unexpired
term , was eligible for a second full term in 1968 , but withdrew from Democratic Primary . Additionally , Gerald Ford , who served out the last two years and
five months of Nixon 's second term , sought a full term , but was defeated by Jimmy Carter in the 1976 election .
</item 10>

<item 11>
President of the United States
Those who supported the Washington administration were referred to as `` pro-administration '' and would eventually form the Federalist Party , while those in
opposition joined the emerging Democratic - Republican Party . Greatly concerned about the very real capacity of political parties to destroy the fragile unity
holding the nation together , Washington remained unaffiliated with any political faction or party throughout his eight - year presidency . He was , and remains
, the only U.S. president never to be affiliated with a political party . Since George Washington , 43 persons have been sworn into the office of president ,
and each has been affiliated with a political party at the time of assuming office . The number of presidents per political party are : 19 with the Republican
Party -- Chester A. Arthur , George H.W. Bush , George W. Bush , Calvin Coolidge , Dwight D. Eisenhower , Gerald Ford , James A. Garfield , Ulysses S. Grant ,
Warren G. Harding , Benjamin Harrison , Rutherford B. Hayes , Herbert Hoover , Abraham Lincoln , William McKinley , Richard Nixon , Ronald Reagan , Theodore
Roosevelt , William Howard Taft , and Donald Trump 15 with the Democratic Party -- James Buchanan , Jimmy Carter ,
</item 11>

<item 12>
President of the United States
A number of presidents have lived for many years after leaving office , and several of them have personally overseen the building and opening of their own
presidential libraries . Some have even made arrangements for their own burial at the site . Several presidential libraries contain the graves of the president
they document , including the Dwight D. Eisenhower Presidential Library , Museum and Boyhood Home in Abilene , Kansas , Richard Nixon Presidential Library and
Museum in Yorba Linda , California , and the Ronald Reagan Presidential Library in Simi Valley , California . These gravesites are open to the general public .
Timeline of presidents Main article : List of Presidents of the United States § Presidents See also Government of the United States portal Curse of Tippecanoe
Imperial Presidency The Imperial Presidency Imperiled presidency List of United States presidential trips Mr. President ( title ) President of the Continental
Congress Presidential $1 Coin Program Presidential M&M 's Second - term curse United States presidential line of succession in fiction Vice President of the
United States White House Office Notes Jump up ^ Donald Trump has announced he will take a salary of only 1 dollar per annum .
</item 12>

<item 13>
Gerald Ford
That year his biological father , whom Ford described as a `` carefree , well - to - do man who did n't really give a damn about the hopes and dreams of his
firstborn son '' , approached Ford while he was waiting tables in a Grand Rapids restaurant . The two `` maintained a sporadic contact '' until Leslie King ,
Sr. 's death in 1941 . Ford said , `` My stepfather was a magnificent person and my mother equally wonderful . So I could n't have written a better prescription
for a superb family upbringing . '' Eagle Scout Gerald Ford ( circled in red ) in 1929 ; Michigan Governor Fred W. Green at far left , holding hat Ford as a
center on the University of Michigan football team , 1933 Ford was involved in the Boy Scouts of America , and earned that program 's highest rank , Eagle Scout
. He is the only Eagle Scout to have ascended to the U.S. Presidency . Ford attended Grand Rapids South High School , where he was a star athlete and captain of
the football team . In 1930 , he was selected to the All - City team of the Grand Rapids City League .
</item 13>

<item 14>
President of the United States
For example , Franklin Delano Roosevelt convened a special session of Congress immediately after the December 7 , 1941 , Japanese sneak attack on Pearl Harbor
and asked for a declaration of war . Ceremonial roles President Woodrow Wilson throws out the ceremonial first ball on Opening Day , 1916 As head of state , the
president can fulfill traditions established by previous presidents . William Howard Taft started the tradition of throwing out the ceremonial first pitch in
1910 at Griffith Stadium , Washington , D.C. , on the Washington Senators ' Opening Day . Every president since Taft , except for Jimmy Carter , threw out at
least one ceremonial first ball or pitch for Opening Day , the All - Star Game , or the World Series , usually with much fanfare . The President of the United
States has served as the honorary president of the Boy Scouts of America since the founding of the organization . Other presidential traditions are associated
with American holidays . Rutherford B. Hayes began in 1878 the first White House egg rolling for local children .
</item 14>

<item 15>
Gerald Ford
After the service , Ford was interred at his Presidential Museum in Grand Rapids , Michigan . Citizens lining outside of the Gerald R. Ford Presidential Museum
in Grand Rapids , Michigan during a public visitation of Ford . Scouting was so important to Ford that his family asked that Scouts participate in his funeral .
A few selected Scouts served as ushers inside the National Cathedral . About 400 Eagle Scouts were part of the funeral procession , where they formed an honor
guard as the casket went by in front of the museum . Ford selected the song to be played during his funeral procession at the U.S. Capitol . After his death in
December 2006 , the University of Michigan Marching Band played the school 's fight song for him one final time , for his last ride from the Gerald R. Ford
Airport in Grand Rapids , Michigan . The State of Michigan commissioned and submitted a statue of Ford to the National Statuary Hall Collection , replacing
Zachariah Chandler . It was unveiled on May 3 , 2011 in the Capitol Rotunda . On the proper right side is inscribed a quotation from a tribute by Thomas P.
</item 15>

<item 16>
President of the United States
Jump up ^ `` Obama signs protection bill for former presidents '' . The Washington Times . January 10 , 2013 . Retrieved August 14 , 2013 . Jump up ^ `` Shock
and Anger Flash Throughout the United States '' . Associated Press . March 31 , 1981 . Retrieved March 11 , 2011 . Jump up ^ `` Four Presidents '' . Reagan
Presidential Library , National Archives and Records Administration . Retrieved April 3 , 2011 . Jump up ^ `` Biography of Richard M. Nixon '' .
obamawhitehouse.archives.gov . , The White House . Jump up ^ 44 U.S.C. § 2112 Further reading Balogh , Brian and Bruce J. Schulman , eds . Recapturing the Oval
Office : New Historical Approaches to the American Presidency ( Cornell University Press , 2015 ) , 311 pp . Bumiller , Elisabeth ( January 2009 ) . `` Inside
the Presidency '' . National Geographic . 215 ( 1 ) : 130 -- 149 . Couch , Ernie .
</item 16>

<item 17>
Vice President of the United States
citizenship by naturalization ) and thus ineligible for the presidency . United States presidential elections Elections by year 1788 -- 89 1792 1796 1800 1804
1808 1812 1816 1820 1824 1828 1832 1836 1840 1844 1848 1852 1856 1860 1864 1868 1872 1876 1880 1884 1888 1892 1896 1900 1904 1908 1912 1916 1920 1924 1928 1932
1936 1940 1944 1948 1952 1956 1960 1964 1968 1972 1976 1980 1984 1988 2000 2008 2012 2016 2020 Elections by state Alabama Alaska Arizona Arkansas California
Colorado Connecticut Delaware Florida Georgia Hawaii Idaho Illinois Indiana Iowa Kansas Kentucky Louisiana Maine Maryland Massachusetts Michigan Minnesota
Mississippi Missouri Montana Nebraska Nevada New Hampshire New Jersey New Mexico New York North Carolina North Dakota Ohio Oklahoma Oregon Pennsylvania Rhode
Island South Carolina South Dakota Tennessee Texas Utah Vermont Virginia Washington Washington , D.C.
</item 17>

<item 18>
Gerald Ford
Legacy of Honor : The Values and Influence of America 's Eagle Scouts . New York : St. Martin 's Press . pp. 12 -- 13 and 87 . ISBN 0 - 312 - 36653 - 1 .
Retrieved December 29 , 2006 . Jump up ^ `` Investigatory Records on Gerald Ford , Applicant for a Commission '' ( PDF ) . Gerald R. Ford Presidential Library .
December 30 , 1941 . Retrieved November 18 , 2010 . Jump up ^ Wertheimer , Linda ( December 27 , 2006 ) . `` Special Report : Former President Gerald Ford Dies
; Sought to Heal Nation Disillusioned by Watergate Scandal '' . National Public Radio . Retrieved April 26 , 2009 . Jump up ^ Perry , Will ( 1974 ) . `` No
Cheers From the Alumni '' . The Wolverines : A Story of Michigan Football ( PDF ) . Huntsville , Alabama : The Strode Publishers . pp. 150 -- 152 . ISBN 0 -
87397 - 055 - 1 .
</item 18>

<item 19>
Gerald Ford
: Zable 1988 : Not presented 1989 : Ebert 1990 : Reagan 1991 : Gibson 1992 : Kemp 1993 : Alexander 1994 : Johnson 1995 : Mathias 1996 : Wooden 1997 : Payne 1998
: Dole 1999 : Richardson 2000 : Staubach 2001 : Cohen 2002 : Shriver 2003 : de Varona 2004 : Page 2005 : Ride 2006 : Kraft 2007 : Tagliabue 2008 : Glenn 2009 :
Albright 2010 : Mitchell 2011 : Dunwoody 2012 : Allen 2013 : Dungy 2014 : Mills 2015 : Jackson 2016 : Ueberroth 2017 : Brooke - Marciniak National Football
Foundation Gold Medal winners 1958 : Dwight D. Eisenhower 1959 : Douglas MacArthur 1960 : Herbert Hoover & Amos Alonzo Stagg 1961 : John F. Kennedy 1962 : Byron
`` Whizzer '' White 1963 : Roger Q. Blough 1964 : Donold B.
</item 19>

<item 20>
Gerald Ford
Capitol Complex , formerly House Annex 2 . Gerald R. Ford Freeway ( Nebraska ) Gerald R. Ford Freeway ( Michigan ) Gerald Ford Memorial Highway , I - 70 in
Eagle County , Colorado Gerald R. Ford International Airport in Grand Rapids , Michigan Gerald R. Ford Library in Ann Arbor , Michigan Gerald R. Ford Museum in
Grand Rapids , Michigan Gerald R. Ford School of Public Policy , University of Michigan Gerald R. Ford Institute of Public Policy , Albion College USS Gerald R.
Ford ( CVN - 78 ) Gerald R. Ford Middle School , Grand Rapids , Michigan President Gerald R. Ford Park in Alexandria , Virginia , located in the neighborhood
where Ford lived while serving as a Representative and Vice President President Ford Field Service Council , Boy Scouts of America The council where he was
awarded the rank of Eagle Scout . Serves 25 counties in Western and Northern Michigan with its headquarters located in Grand Rapids , Michigan . See also ( edit
) List of Freemasons List of Presidents of the United States List of Presidents of the United States by previous experience Presidents of the United States on
U.S. postage stamps References ( edit ) Jump up ^ Frum , David ( 2000 ) .
</item 20>
=== END ITEM id=a1417acdfac5cb07 ===

=== ITEM id=068965bff1d0e7de ===
Gold sentences and facts:
Sentence 0:  She is married to Scott Stapp, former frontman of the band Creed, and current frontman for the band Art of Anarchy.
  Fact 0.0: The woman described is married to Scott Stapp.
  Fact 0.1: Scott Stapp is a former frontman of the band Creed.
  Fact 0.2: Scott Stapp is the current frontman for the band Art of Anarchy.
Sentence 1:  The band's third album, "Weathered", was released in 2001 with Tremonti handling bass before the band disbanded in 2004 due to increasing tension between members.
  Fact 1.0: The band's third album, “Weathered”, was released in 2001.
  Fact 1.1: Tremonti handled bass when “Weathered” was released.
  Fact 1.2: The band disbanded in 2004.
  Fact 1.3: The band disbanded in 2004 due to increasing tension between members.

Retrieved items:
<item 1>
A Compilation of Scott Weiland Cover Songs
A Compilation of Scott Weiland Cover Songs is a compilation album and third solo studio album by Stone Temple Pilots frontman Scott Weiland, released on August
30, 2011.

 The album consists entirely of cover songs, featuring an array of covers of artists that inspired Weiland, such as David Bowie, The Beatles, The Rolling
Stones, and The Smiths.

 The album was originally set to be released together with Weiland's memoir "Not Dead & Not for Sale" but Weiland decided later to release the album by itself
exclusively in digital format.
</item 1>

<item 2>
Creedence Clearwater Revisited
Creedence Clearwater Revisited is an American rock band formed in 1995 by two former members of Creedence Clearwater Revival – a much more well-known band with
a very similar name.

 It is known for playing the music that was originally made famous by Creedence Clearwater Revival.

 The two common band members are Stu Cook (bass) and Doug "Cosmo" Clifford (drums).
</item 2>

<item 3>
The Preytells
The Preytells were an Australian indie rock band from Perth, formed in 2004 by Jessica Bennett (a.k.a. Audrey Tell) on lead guitar and backing vocals, Simon
Okely (a.k.a. Will Tell) on guitar and lead vocals, Jaclyn Pearson on drums and percussion and Cameron Stewart on bass guitar and backing vocals.

 Their sole album, "Flood Songs/June Songs", was issued in September 2009; before they disbanded later that year.

 Their single, "Shout!"

 ( May 2008), was nominated for WAM Song of the Year in the Pop category in 2008; while, "Lord Hold My Hand", was nominated for the same category in 2009.
</item 3>

<item 4>
Zachary Throne
As a singer, Zachary has sung on many TV and radio jingles.

 He provided the singing voice for the character, "Mark Winkle" on the television series, "California Dreams" as well as the singing voice for the character,
"Greg Brady" in the films, "The Brady Bunch Movie" and "A Very Brady Sequel".

 Currently, he resides in Las Vegas, Nevada where he performs in many shows.

 From 2012-2014, he was the lead singer/lead guitar player/bass player for the Sin City Sinners, a group that also featured former Faster Pussycat guitarist and
co-founder Brent Muscat as well as Slash bass player, Todd Kerns.

 .

 With the group, he recorded two albums, "DIVEBAR Days Revisited" and "A Sinners Christmas 2", both released in 2013.
</item 4>

<item 5>
Jaclyn Stapp
Jaclyn Nesheiwat Stapp (born July 29, 1980) is a beauty queen, philanthropist and fashion model with pageant roots in Florida and New York.

 She is married to Scott Stapp, former frontman of the band Creed, and current frontman for the band Art of Anarchy.

 Her most notable titles include Mrs. Florida America 2008 and Miss New York USA 2004.

 She is executive director of The Scott Stapp With Arms Wide Open Foundation.
</item 5>

<item 6>
Creed (band)
Creed is an American rock band formed in 1993 in Tallahassee, Florida.

 The band's best-known line-up consists of lead vocalist Scott Stapp, guitarist and vocalist Mark Tremonti, bassist Brian Marshall, and drummer Scott Phillips.

 Creed released two studio albums, "My Own Prison" in 1997 and "Human Clay" in 1999, before Marshall left the band in 2000.

 The band's third album, "Weathered", was released in 2001 with Tremonti handling bass before the band disbanded in 2004 due to increasing tension between
members.

 Tremonti, Marshall, and Phillips went on to found Alter Bridge while Stapp followed a solo career.
</item 6>

<item 7>
The J. Geils Band
The J. Geils Band was an American rock band formed in 1968, in Worcester, Massachusetts, under the leadership of guitarist John "J." Geils.

 The other band members included vocalist Peter Wolf, harmonica player Richard "Magic Dick" Salwitz, drummer Stephen Bladd, vocalist/keyboardist Seth Justman
and bassist Danny Klein.

 Wolf and Justman served as principal songwriters.

 The band played R&B-influenced blues rock during the 1970s and soon achieved commercial success before moving towards a more mainstream radio-friendly sound in
the early 1980s, which brought the band to its commercial peak.

 After Wolf left the band in 1983 to pursue a solo career, the band released one more album in 1984 with Justman on lead vocals before breaking up in 1985.

 Beginning in 1999, the band had several reunions prior to the death of its namesake founder J. Geils on April 11, 2017.
</item 7>

<item 8>
Jason White (musician)
Jason White (born November 11, 1973) is an American musician, best known as the current touring guitarist for the American punk rock band Green Day.

 He has played as a touring member of Green Day since 1999.

 However, in 2012, he was promoted to being an official member of the band before demoting himself back to his touring guitarist role in 2016.

 He is also the guitarist/vocalist for the Californian punk band Pinhead Gunpowder, lead guitarist/lead vocalist for California, and co-founder of Adeline
Records alongside Billie Joe Armstrong.
</item 8>

<item 9>
Billy Corgan
William Patrick "Billy" Corgan Jr. (born March 17, 1967) is an American musician, songwriter, producer, poet, and entrepreneur.

 He is best known as the lead singer, primary songwriter, guitarist, and sole permanent member of The Smashing Pumpkins.

 Formed by Corgan and guitarist James Iha in Chicago, Illinois, in 1988, the band quickly gained steam with the addition of bassist D'arcy Wretzky and drummer
Jimmy Chamberlin.

 Strong album sales and large-scale tours propelled the band's increasing fame in the 1990s until their break-up in 2000.

 Corgan started a new band called Zwan, and after their quick demise, he released a solo album ("TheFutureEmbrace") and a collection of poetry ("Blinking with
Fists") before setting his sights on reforming Smashing Pumpkins.
</item 9>

<item 10>
Jimmy Chamberlin
James Joseph Chamberlin (born June 10, 1964) is an American drummer and record producer.

 He is best known as the drummer for the alternative rock band The Smashing Pumpkins.

 Following the 2000 breakup of the band, Chamberlin joined Pumpkins frontman Billy Corgan in the supergroup Zwan and also formed his own group, the Jimmy
Chamberlin Complex.

 In 2005, Chamberlin joined Corgan in reforming The Smashing Pumpkins; he eventually left the group in March 2009, though he returned again in 2015 for a summer
tour.

 He performed in the group Skysaw until 2012.

 He is currently active under the Jimmy Chamberlin Complex name.

 In addition to his current work as CEO, Chamberlin has joined Chicago jazz saxophonist Frank Catalano for a string of 2013–15 performances in the Chicago area.

 An EP by Catalano and Chamberlin "Love Supreme Collective - EP" was released on the 29th of July 2014.
</item 10>

<item 11>
The Replacements (band)
The Replacements were an American rock band formed in Minneapolis, Minnesota, in 1979.

 Initially a punk rock band, they are considered pioneers of alternative rock.

 The band was composed of the guitarist and vocalist Paul Westerberg, guitarist Bob Stinson, bass guitarist Tommy Stinson and drummer Chris Mars for most of its
career.

 Following several acclaimed albums, including "Let It Be" and "Tim", Bob Stinson left the band in 1986, and Slim Dunlap joined as lead guitarist.

 Steve Foley replaced Mars in 1990.

 Towards the end of the band's career, Westerberg exerted more control over the creative output.

 The group disbanded in 1991, with the members eventually pursuing various projects.

 A reunion was announced on October 3, 2012.

 The Replacements never had significant commercial success, except for "I'll Be You", which hit number 1 on the "Billboard" Alt Rock chart, but they influenced
numerous alternative rock acts.
</item 11>

<item 12>
Fastbacks
Fastbacks were a Seattle, Washington, punk rock band.

 Formed in 1979 by songwriter/guitarist Kurt Bloch (born August 28, 1960), and friends Lulu Gargiulo (guitar and vocals, born October 12, 1960) and Kim Warnick
(bass and vocals, born April 7, 1959), they disbanded in 2001.

 Their sound mixed a generally punk rock approach to vocals and sound textures with poppy tunes and strong musicianship.
</item 12>

<item 13>
Scott Weiland and the Wildabouts
Scott Weiland and the Wildabouts (sometimes billed simply as The Wildabouts) were a rock and roll band formed sometime around 2012 by former Stone Temple Pilots
and Velvet Revolver lead singer Scott Weiland, along with bassist Tommy Baker, guitarist Jeremy Brown, and multi-instrumentalist Doug Grean.

 The Wildabouts were marred with several roster changes (including the death of guitarist Jeremy Brown) and ultimately disbanded after Weiland's sudden death on
a tour bus in late 2015.
</item 13>

<item 14>
Scott Weiland
Scott Richard Weiland ( ; born Scott Richard Kline; October 27, 1967 – December 3, 2015) was an American musician, singer and songwriter.

 During a career spanning three decades, Weiland was best known as the lead singer of the band Stone Temple Pilots from 1989 to 2002 and 2008 to 2013.

 He was also a member of supergroup Velvet Revolver from 2003 to 2008 and recorded one album with another supergroup, Art of Anarchy.

 He established himself as a solo artist as well, releasing three studio albums, two cover albums, and collaborations with several other musicians throughout
his career.
</item 14>

<item 15>
Rock Star Supernova
Rock Star Supernova was a reality television-formed supergroup consisting of drummer Tommy Lee (Mötley Crüe), bassist Jason Newsted (ex-Metallica), guitarist
Gilby Clarke (ex-Guns N' Roses) and singer Lukas Rossi.

 The band was formed during the second season of the Rock Star Reality TV series which was called .
</item 15>

<item 16>
American Hi-Fi
American Hi-Fi is an American rock band formed in Boston in 1998.

 The band consists of lead vocalist/rhythm guitarist Stacy Jones, lead guitarist Jamie Arentzen, bassist/backing vocalist Drew Parsons, and drummer Brian Nolan.

 Prior to the group's formation, Stacy Jones was well known for being a drummer in the successful alternative rock bands Veruca Salt and Letters to Cleo.

 American Hi-Fi has a close relationship with Miley Cyrus, whose band shares two members with American Hi-Fi.

 The group has a mixed musical style that includes influences from pop punk, alternative rock, and power pop.
</item 16>

<item 17>
Doug Clifford
Douglas "Cosmo" Clifford (born April 24, 1945 in Palo Alto, California) is an American drummer, best known as a founding member of Creedence Clearwater Revival.

 After the group dissolved in the early 1970s, Clifford released a solo album and later joined CCR bassist Stu Cook in the Don Harrison Band.

 In 1995, Clifford and Cook formed the band Creedence Clearwater Revisited, performing live versions of Creedence Clearwater Revival songs.
</item 17>

<item 18>
The Studdogs
The band was signed by Orange Recordings in Los Angeles and toured all over the country, sharing bills with the Demolition Doll Rods, Bob Log III, The
Fleshtones, and Immortal Lee County Killers and a one-time show with the Suicide Girls Burlesque Tour in Orlando.

 While in the Studdogs, Rich Evans began promoting concerts under the tag "Mutiny Productions".

 He now heads the independent "Florida's Dying" label, promoting and releasing material from the Florida-underground music scene.

 Kyle Justin joined the band on drums in early 2002 to replace Jason, who was moving to Texas.

 Kyle vacated his position as drummer in 2003 to pursue a music career in Los Angeles.

 Eric Gebhardt left the band in 2005 to pursue a solo career under the alias Red Mouth.
</item 18>

<item 19>
Creedence Clearwater Revival: Box Set
Creedence Clearwater Revival: Box Set is a box set by Creedence Clearwater Revival, released in 2001.

 It contains all of their complete studio albums, two complete live albums, and material recorded by the band under their previous names "The Golliwogs" and
"The Blue Velvets".

 In November 2013 the box set was reissued with different artwork.

 This box set spans their career, and contains all of their complete materials.
</item 19>

<item 20>
Creedence Clearwater Revival (album)
Creedence Clearwater Revival is the debut studio album by the American rock band Creedence Clearwater Revival, released in 1968.
</item 20>
=== END ITEM id=068965bff1d0e7de ===

=== ITEM id=5fd015e9144a343c ===
Gold sentences and facts:
Sentence 0: Cantarella was a poison allegedly used by the Borgias during the papacy of Pope Alexander VI.
  Fact 0.0: Cantarella was a poison
  Fact 0.1: Cantarella was allegedly used by the Borgias
  Fact 0.2: The alleged use of Cantarella by the Borgias occurred during the papacy of Pope Alexander VI
Sentence 1:  The use of this poison is not well documented in any of the papal records and it was most likely conceived after 1503 as part of Pope Julius II's effort to remove his name from the records.
  Fact 1.0: The use of Cantarella is not well documented in any of the papal records
  Fact 1.1: Cantarella was most likely conceived after 1503
  Fact 1.2: Cantarella was most likely conceived as part of Pope Julius II's effort to remove his name from the records
Sentence 2: Damnatio memoriae is a modern Latin phrase literally meaning "condemnation of memory", meaning that a person must not be remembered.
  Fact 2.0: Damnatio memoriae is a modern Latin phrase
  Fact 2.1: Damnatio memoriae literally means condemnation of memory
  Fact 2.2: Damnatio memoriae means that a person must not be remembered

Retrieved items:
<item 1>
Felice della Rovere
Felice della Rovere (c. 1483 – September 27, 1536), also known as Madonna Felice, was the illegitimate daughter of Pope Julius II.

 One of the most powerful women of the Italian Renaissance, she was born in Rome around 1483 to Lucrezia Normanni and Cardinal Giuliano della Rovere, later Pope
Julius II.

 Felice was well educated, became accepted into close courtly circles of aristocratic families, and formed friendships with scholars and poets through her
education and genuine interest in humanism.

 Through the influence of her father, including an arranged marriage to Gian Giordano Orsini, she wielded extraordinary wealth and influence both within and
beyond the Roman Curia.

 In particular, she negotiated a peace between Julius II and the Queen of France, and held the position of Orsini Signora for over a decade following the death
of her husband in 1517.

 Felice further increased her power through a castle that she bought with money received from her father, the Castle at Palo, and through her involvement in the
grain trade.
</item 1>

<item 2>
Dictatus papae
Dictatus papae is a compilation of 27 statements of powers arrogated to the Pope that was included in Pope Gregory VII's register under the year 1075.

 Some historians argue that it was written (or dictated) by Gregory VII himself; others argue that it has been inserted in the register at a later date, and
that it had a different origin.

 In 1087 Cardinal Deusdedit published a collection of decretals, dedicated to Pope Victor III, that embodied the law of the Church – Canon law – which he had
compiled from many sources, both legitimate and false (see Pseudo-Isidore).

 The "Dictatus papae" agrees so clearly and closely with this collection that some have argued the "Dictatus" must have been based on it; and so must be of a
later date of compilation and insertion in the papal register than 1087.
</item 2>

<item 3>
Dionigi di Borgo San Sepolcro
Dionigi joined the Order of Hermits at the Augustinian monastery in Borgo San Sepolcro at an early age.

 The convent had been founded in 1281 and was located in the valley of Spoleto.

 He was sent to study theology at the Sorbonne in Paris and graduated "baccalaureus sententiarius" during the academic year 1317-18.

 About 1324 he obtained a doctorate in theology and was a professor at Borgo San Sorbonne through 1328.

 While in Paris, he practised astrology, and predicted the unexpected death of Castruccio Castracani.

 Giovanni Villani wrote him with the latest news from Italy, deeply concerned about what Castracani and Emperor Louis the Bavarian were about to do; Dionigi
wrote back, saying that none of those things would happen, because Castracani was about to die — and he did.
</item 3>

<item 4>
Pesaro Madonna
The Pesaro Madonna (Italian: "Pala Pesaro" ) (better known as the Madonna di Ca' Pesaro) is a painting by the Italian Renaissance master Titian, commissioned by
Jacopo Pesaro, whose family acquired in 1518 the chapel in the Frari Basilica in Venice for which the work was painted, and where it remains today.

 Jacopo was Bishop of Paphos, in Cyprus, and had been named commander of the papal fleet by the Borgia pope, Alexander VI.

 This painting recalls one of Titian's earliest paintings "Jacopo Pesaro being presented by Pope Alexander VI to Saint Peter", c. 1510-11
</item 4>

<item 5>
Pedro Luis de Borja Lanzol de Romaní
Pedro Luis de Borja Lanzol de Romaní, O.S.Io.Hieros.

 (1472–1511) was a Roman Catholic cardinal and cardinal-nephew and papal military leader.

 He received a wide variety of sinecures during the papacy of his great-uncle, Pope Alexander VI, but was exiled to Naples on the election of Borja rival Pope
Julius II.

 Borja also fought with the Knights Hospitaller in Jerusalem and Rhodes.
</item 5>

<item 6>
Sicut Dudum
Sicut Dudum (English: "Just As Long Ago" ) is a papal bull promulgated by Pope Eugene IV in Florence on January 13, 1435, which forbade the enslavement of local
natives in the Canary Islands who had converted or were converting to Christianity.

 "Sicut Dudum" was meant to reinforce "Creator Omnium", issued the previous year, condemning Portuguese slave raids in the Canary Islands.

 Over forty years after "Creator Omnium" and "Sicut Dudum, Pope Sixtus IV found it necessary repeat the prohibition in his papal bull "Regimini Gregis" which
threatened the excommunication of all captains or pirates who enslaved Christians.
</item 6>

<item 7>
Cantarella
Cantarella was a poison allegedly used by the Borgias during the papacy of Pope Alexander VI.

 It was probably a variation of arsenic or cantharidin powder (made from blister beetles) .

 The use of this poison is not well documented in any of the papal records and it was most likely conceived after 1503 as part of Pope Julius II's effort to
remove his name from the records.
</item 7>

<item 8>
Battle of Cingoli
The Battle of Cingoli was fought in 1250 between the forces of the Holy Roman Empire and the armies of the Guelphs and the Papal States, the area being so
notable due to its nickname as "The Balcony of Marche".

 The Imperial forces inflicted a crushing defeat on the Pope's factions.

 After the battle, Frederick II, Holy Roman Emperor was smitten with leprosy, and Pope Innocent IV declared the illness to be an act of God.

 This was most probably due to the Emperor's excommunication; a common threat and practice for subduing overconfident Catholic leadership.
</item 8>

<item 9>
Lucrezia Borgia (play)
Lucrezia Borgia (French: "Lucrèce Borgia" ) is an 1833 play by the French writer Victor Hugo.

 It is a historical work portraying the Renaissance-era Italian aristocrat Lucrezia Borgia.

 The play (along with "Angelo, Tyrant of Padua") is believed to have been a major influence on Oscar Wilde's "The Duchess of Padua" (1891).
</item 9>

<item 10>
Papal conclave, September 1503
The papal conclave of September 1503 elected Pope Pius III to succeed Pope Alexander VI.

 Due to the Italian Wars, the College of Cardinals was surrounded by three potentially hostile armies, loyal to Louis XII of France, Ferdinand II of Aragon, and
Cesare Borgia (the cardinal-nephew of Alexander VI).
</item 10>

<item 11>
Treaty of Ceprano (1230)
The Treaty of Ceprano was signed in Ceprano on August 1230 between Pope Gregory IX and Holy Roman Emperor Frederick II.

 Based on the terms of the accord, Frederick agreed not to violate any territories held by the Papacy.

 In return for Frederick's concessions in Sicily, the Pope removed his sentence of excommunication.

 Overall, the treaty helped to establish lines of reconciliation between the Holy Roman Empire and the Roman Catholic Church.
</item 11>

<item 12>
Papal election, 1241
The papal election, following the death of Pope Gregory IX, from September 21 to October 25, 1241 elected Cardinal Goffredo da Castiglione as Pope Celestine IV.

 The election took place during the first of many protracted "sede vacantes" of the Middle Ages, and like many of them was characterized by disputes between
popes and the Holy Roman Emperor.

 Specifically, the election took place during the war between Frederick II, Holy Roman Emperor against the Lombard League and the deceased pontiff, Pope Gregory
IX, with Italy divided between pro-Papal and pro-Imperial factions known as the Guelphs and Ghibellines.
</item 12>

<item 13>
Pier Luigi de Borgia, 1st duke of Gandía
Pier Luigi de Borgia, 1st duke of Gandía (Spanish: "Pedro Luis de Borja" , Latin: "Petrus Ludovicus de Boria" ) (1458 or 1460–1488 or 1491) was a Valencian
noble.

 Pier Luigi was the son of Cardinal Rodrigo Borgia (later Pope Alexander VI), and half-brother of Cesare Borgia, Gioffre Borgia, Giovanni Borgia and Lucrezia
Borgia.
</item 13>

<item 14>
Giovanni Borgia (Infans Romanus)
Giovanni Borgia (March 1498 – 1548), known as the Infans Romanus ("the Roman child"), was born into the House of Borgia in secret and is of unclear parentage.

 Speculations of the child's parentage involve either Lucrezia Borgia with her alleged lover, Perotto Calderon or Cesare Borgia, or Pope Alexander VI as his
father.

 Cesare Borgia's biographer Rafael Sabatini says that the truth is fairly clear: Alexander fathered the child with an unknown Roman woman.
</item 14>

<item 15>
Damnatio memoriae
Damnatio memoriae is a modern Latin phrase literally meaning "condemnation of memory", meaning that a person must not be remembered.
</item 15>

<item 16>
Portrait of Pope Julius II
Portrait of Pope Julius II is an oil painting of 1511–12 by the Italian High Renaissance painter Raphael.

 The portrait of Pope Julius II was unusual for its time and would carry a long influence on papal portraiture.

 From early in its life, it was specially hung at the pillars of the church of Santa Maria del Popolo, on the main route from the north into Rome, on feast and
high holy days.

 Giorgio Vasari, writing long after Julius' death, said that "it was so lifelike and true it frightened everyone who saw it, as if it were the living man
himself".
</item 16>

<item 17>
Trial of Trebonius
The Trial of Trebonius refers to the military trial of the Roman soldier Trebonius for the killing of Gaius Lusius, his superior officer and nephew of the Roman
General and Consul Gaius Marius.

 The trial serves to show Marius’ impartiality when dealing out justice that made him popular among his soldiers as well as the common Roman citizen.

 Valerius Maximus calls Trebonius Gaius Plotius.

 Because Plutarch says that this even contributed to Marius' third election as consul, this most likely takes place in 104 BC.

 This event does not refer to Gaius Trebonius, one of the allies and later assassins of Julius Caesar.
</item 17>

<item 18>
Pope Julius II
Pope Julius II (Italian: "Papa Giulio II" ; Latin: "Iulius II" ) (5 December 1443 – 21 February 1513), born Giuliano della Rovere, and nicknamed "The Fearsome
Pope" and "The Warrior Pope", was Pope from 1 November 1503 to his death in 1513.

 His papacy was marked by an active foreign policy, ambitious building projects, and patronage of the arts—he commissioned the destruction and rebuilding of St.
Peter's Basilica, and Michelangelo's decoration of the ceiling of the Sistine Chapel.

 In addition to an active military policy, he personally led troops into battle on at least two occasions, the first to expel Giovanni Bentivoglio from Bologna
(17 August 1506–23 March 1507), and the second in an attempt to recover Ferrara for the Papal States (1 September 1510–29 June 1512).
</item 18>

<item 19>
The Agony and the Ecstasy (film)
The Agony and the Ecstasy is a 1965 American film directed by Carol Reed, starring Charlton Heston as Michelangelo and Rex Harrison as Pope Julius II.

 The film was partly based on Irving Stone's biographical novel of the same name.

 This film deals with the conflicts of Michelangelo and Pope Julius II during the painting of the Sistine Chapel's ceiling.

 It also features a soundtrack co-written by prolific composers Alex North and Jerry Goldsmith.
</item 19>

<item 20>
Dum Diversas
Dum Diversas (English: "Until different") is a papal bull issued on 18 June 1452 by Pope Nicholas V.

 It authorized Afonso V of Portugal to conquer Saracens and pagans and consign them to "perpetual servitude".

 Pope Calixtus III reiterated the bull in 1456 with "Inter Caetera" (not to be confused with Alexander VI's), renewed by Pope Sixtus IV in 1481 and Pope Leo X
in 1514 with "Precelse denotionis".

 The concept of the consignment of exclusive spheres of influence to certain nation states was extended to the Americas in 1493 by Pope Alexander VI with "Inter
caetera".
</item 20>
=== END ITEM id=5fd015e9144a343c ===
