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

=== ITEM id=ecbed00c5aaba378 ===
Gold sentences and facts:
Sentence 0: `` Lord Have Mercy on the Working Man '' is a song written by Kostas and recorded by American country music singer Travis Tritt . It was released in August 1992 as the first of five singles from his third studio album , T-R-O-U-B-L-E . The song became Tritt 's tenth entry on the Billboard Hot Country Singles & Tracks ( now Hot Country Songs ) charts , where it peaked at number 5 .
  Fact 0.0: Lord Have Mercy on the Working Man is a song.
  Fact 0.1: Kostas wrote the song Lord Have Mercy on the Working Man.
  Fact 0.2: Travis Tritt, an American country music singer, recorded the song Lord Have Mercy on the Working Man.
  Fact 0.3: Lord Have Mercy on the Working Man was released in August 1992.
  Fact 0.4: Lord Have Mercy on the Working Man was the first of five singles from Travis Tritt's third studio album T-R-O-U-B-L-E.
  Fact 0.5: Lord Have Mercy on the Working Man became Travis Tritt's tenth entry on the Billboard Hot Country Singles & Tracks charts.
  Fact 0.6: The Billboard Hot Country Singles & Tracks chart is now called Hot Country Songs.
  Fact 0.7: Lord Have Mercy on the Working Man peaked at number 5 on the Billboard chart.
Sentence 1: `` Lord Have Mercy on the Working Man '' Single by Travis Tritt from the album T-R-O-U-B-L-E B - side `` Lord Have Mercy on the Working Man '' ( album version ) Released August 10 , 1992 Format CD single Genre Country Length 4 : 55 ( album version ) Label Warner Bros. Nashville Songwriter ( s ) Kostas Producer ( s ) Gregg Brown Travis Tritt singles chronology `` Nothing Short of Dying '' ( 1992 ) `` Lord Have Mercy on the Working Man '' ( 1992 ) `` Can I Trust You with My Heart '' ( 1992 ) `` Nothing Short of Dying '' ( 1992 ) ' `` Lord Have Mercy on the Working Man '' ' ( 1992 ) `` Can I Trust You with My Heart '' ( 1992 )
  Fact 1.0: Lord Have Mercy on the Working Man is a single by Travis Tritt from the album T-R-O-U-B-L-E.
  Fact 1.1: The B-side of the single is Lord Have Mercy on the Working Man (album version).
  Fact 1.2: The single was released on August 10, 1992.
  Fact 1.3: The single format is CD single.
  Fact 1.4: The genre of the single is country.
  Fact 1.5: The album version of the song has a length of 4:55.
  Fact 1.6: The label of the single is Warner Bros. Nashville.
  Fact 1.7: Kostas is the songwriter of Lord Have Mercy on the Working Man.
  Fact 1.8: Gregg Brown is the producer of Lord Have Mercy on the Working Man.
  Fact 1.9: The Travis Tritt singles chronology lists Nothing Short of Dying (1992), Lord Have Mercy on the Working Man (1992), and Can I Trust You with My Heart (1992).
  Fact 1.10: The Travis Tritt singles chronology then repeats Nothing Short of Dying (1992), Lord Have Mercy on the Working Man (1992), and Can I Trust You with My Heart (1992).

Retrieved items:
<item 1>
God Save the Queen
Bid strife and hatred cease Bid hope and joy increase Spread universal peace God save us all ! Historic alternative verses ( edit ) Around 1745 , anti-Jacobite
sentiment was captured in a verse appended to the song , with a prayer for the success of Field Marshal George Wade 's army then assembling at Newcastle . These
words attained some short - term use , although they did not appear in the published version in the October 1745 Gentleman 's Magazine . This verse was first
documented as an occasional addition to the original anthem by Richard Clark in 1822 , and was also mentioned in a later article on the song , published by the
Gentleman 's Magazine in October 1836 . Therein , it is presented as an `` additional verse ... though being of temporary application only ... stored in the
memory of an old friend ... who was born in the very year 1745 , and was thus the associate of those who heard it first sung '' , the lyrics given being : Lord
, grant that Marshal Wade , May by thy mighty aid , Victory bring . May he sedition hush , and like a torrent rush , Rebellious Scots to crush , God save the
King .
</item 1>

<item 2>
The Deer Hunter
I 'd been working 20 hours a day for a month . I got on the plane the next day , and I went back to Manhattan and my carpenter job . '' Deeley 's reaction to
the revised script ( edit ) Deeley felt the revised script , now called The Deer Hunter , broke fresh ground for the project . The protagonist in the Redeker /
Garfinkle script , Merle , was an individual who sustained a bad injury in active service and was damaged psychologically by his violent experiences , but was
nevertheless a tough character with strong nerves and guts . Cimino and Washburn 's revised script distilled the three aspects of Merle 's personality and
separated them out into three distinct characters . They became three old friends who grew up in the same small industrial town and worked in the same steel
mill , and in due course were drafted together to Vietnam . In the original script , the roles of Merle ( later renamed Mike ) and Nick were reversed in the
last half of the film . Nick returns home to Linda , while Mike remains in Vietnam , sends money home to help Steven , and meets his tragic fate at the Russian
roulette table .
</item 2>

<item 3>
Lord Have Mercy on the Working Man
It was released in August 1992 as the first of five singles from his third studio album , T-R-O-U-B-L-E . The song became Tritt 's tenth entry on the Billboard
Hot Country Singles & Tracks ( now Hot Country Songs ) charts , where it peaked at number 5 . Contents ( hide ) 1 Content 2 Critical reception 3 Music video 4
Chart performance 5 References 6 External links Content ( edit ) `` Lord Have Mercy on the Working Man '' is a moderate up - tempo whose lyrics centralize on a
theme of economic injustice towards blue collar workers . The instrumentation features various forms of percussion from Sam Bacco , including crotales , wobble
board , spoons and a broom . Richard Bennett and Wendell Cox play guitar solos before the third verse , and Brooks & Dunn , T. Graham Brown , George Jones ,
Little Texas , Dana McVicker , Tanya Tucker and Porter Wagoner all sing background vocals on the final chorus .
</item 3>

<item 4>
Sacrifice (song)
The lyrics are by Bernie Taupin and the music by John . The song appears on the 1989 album Sleeping with the Past . It was first released in October 1989 , then
in 1990 , and was the second single from the album . It achieved success , particularly in France and the UK , where it became his first solo chart - topper ,
spending five weeks at the top . A country music cover of the song was performed by Don Henley and Vince Gill as part of the 2018 tribute album Restoration :
Reimagining the Songs of Elton John and Bernie Taupin . Contents ( hide ) 1 Overview 1.1 Background and writing 1.2 Music video 1.3 Chart performance 2 Track
listings 3 Charts and sales 3.1 Weekly charts 3.2 Year - end charts 3.3 Certifications and sales 4 Personnel 5 References 6 External links Overview ( edit )
Background and writing ( edit ) `` Sacrifice '' is inspired both by the Aretha Franklin song `` Do Right Woman , Do Right Man '' and described as a Percy Sledge
song by Elton John .
</item 4>

<item 5>
Lord Have Mercy on the Working Man
Critical reception ( edit ) Teresa M. Walker , in her review for the Gainesville Sun , said that with the assistance from superstars on the final chorus , the
song `` should shoot up the charts . '' Dave Larsen of the Dayton Daily News cited it as one of the stronger tracks on the album , saying that the album ``
works best when Tritt sticks with the populist approach . '' Alanna Nash of Entertainment Weekly said of the song , `` Tritt finds a solid image for his laborer
's lament ( ... ) But the melody is so slight that he resorts to an acoustic arrangement that evokes Jimmie Rodgers and the young Roy Acuff . '' Deborah Evans
Price , of Billboard magazine gave the song a mixed review , saying that while the final chorus of song features famous country artists , it was too bad that
the entire song is n't as strong as the last verse . Music video ( edit ) Jack Cole directed the song 's music video .
</item 5>

<item 6>
What a Friend We Have in Jesus
The tune was in the labor protest movement due to its wide popularity . `` Dump the Bosses Off Your Backs '' ( words by John Brill ) was published in the IWW ``
Little Red Songbook '' and has been recorded by dozens of artists including Utah Phillips , Anne Feeney , and Joe Glazer . A Norwegian version was used in the
film Trollhunter . Published versions ( edit ) Rise Up Singing , page 98 The Lutheran Hymnal , hymn # 457 References ( edit ) Wikisource has original text
related to this article : What a Friend We Have in Jesus Jump up ^ `` What a Friend We Have in Jesus '' . Retrieved 2007 - 05 - 03 . Jump up ^ Polack , W.G. (
1941 ) . Handbook to the Lutheran Hymnal . St. Louis : Concordia . p. 323 . Jump up ^ `` Washington Phillips discography '' . wirz.de . Retrieved August 24 ,
2015 . Jump up ^ George Washington Phillips : Jesus Is My Friend at AllMusic .
</item 6>

<item 7>
God Save the Queen
p. 203 . Jump up ^ White , Richard Grant ( 1861 ) . National Hymns : How They are Written and how They are Not Written . Rudd & Carleton . p. 42 . Jump up ^
Dana , Charles Anderson ( 1882 ) . Household Book of Poetry . p. 384 . Jump up ^ Hymns Ancient and Modern , Revised Version . SCM - Canterbury Press Ltd. 1982 .
p. 504 . ISBN 0 - 907547 - 06 - 0 . Jump up ^ Baden - Powell , Robert ( 1908 ) . Scouting for Boys . p. 341 . Jump up ^ Official versions published by Kneller
Hall Royal Military School of Music Jump up ^ Jeffrey Richards ( 2002 ) . Imperialism And Music : Britain 1876 - 1953 . Manchester University Press . p. 120 .
ISBN 0719045061 . Jump up ^ Richards p. 91 Jump up ^ Dearmer , Percy ; Vaughan Williams , Ralph ( 1925 ) . Songs of Praise .
</item 7>

<item 8>
God Save the Queen
: Dean and Chapter of Westminster , 2009 , retrieved 20 August 2009 , Meanwhile the choir sings the anthem Zadok the Priest , the words of which ( from the
first Book of Kings ) have been sung at every coronation since King Edgar 's in 973 . Since the coronation of George II in 1727 the setting by Handel has always
been used . Jump up ^ Wood , William ( 1919 ) . Flag and Fleet : How the British Navy Won the Freedom of the Seas . Macmillan . Jump up ^ `` The Watchword in
the Night shall be , ' God save King Henrye ! ' The other shall answer , ' Long to raign over Us ! ' Jump up ^ The Gentleman 's Magazine Vol. 15 , October 1745
, p. 552 ^ Jump up to : Scholes p. 412 Jump up ^ God Save the King , William H. Cummings , Novello and Company Ltd , London 1902 Jump up ^ Mackay , Charles (
1851 ) . The Book of English Songs : From the Sixteenth to the Nineteenth Century . p. 203 .
</item 8>

<item 9>
Lord Have Mercy on the Working Man
Dying '' T-R-O-U-B-L-E `` Lord Have Mercy on the Working Man '' `` Can I Trust You with My Heart '' `` T-R-O-U-B-L-E '' `` Looking Out for Number One '' ``
Worth Every Mile '' Ten Feet Tall and Bulletproof `` Foolish Pride '' `` Ten Feet Tall and Bulletproof '' `` Between an Old Memory and Me '' `` Tell Me I Was
Dreaming '' Greatest Hits : From the Beginning `` Sometimes She Forgets '' `` Only You ( And You Alone ) '' The Restless Kind `` More Than You 'll Ever Know ''
`` Where Corn Do n't Grow '' `` She 's Going Home with Me '' `` Helping Me Get Over You '' ( With Lari White ) `` Still in Love with You '' No More Looking over
My Shoulder `` If I Lost You '' `` No More Looking Over My Shoulder '' `` Start the Car '' Down the Road I Go `` Best of Intentions '' `` It 's a Great Day to
Be Alive '' `` Love of a Woman '' `` Modern Day Bonnie and Clyde '' Strong Enough `` Strong Enough to Be Your Man '' `` Country Ai n't Country '' My Honky Tonk
History `` The Girl 's Gone Wild '' ``
</item 9>

<item 10>
Lord Have Mercy on the Working Man
On'ry and Mean '' Retrieved from `` https://en.wikipedia.org/w/index.php?title=Lord_Have_Mercy_on_the_Working_Man&oldid=789364103 '' Categories : 1992 singles
Travis Tritt songs Songs written by Kostas ( songwriter ) Warner Bros. Records singles 1992 songs Hidden categories : Articles with hAudio microformats
Singlechart usages for Canadacountry Singlechart called without artist Singlechart called without song Singlechart usages for Billboardcountrysongs Talk
Contents About Wikipedia Add links This page was last edited on 6 July 2017 , at 22 : 41 . Text is available under the Creative Commons Attribution - ShareAlike
License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the
Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 10>

<item 11>
Lord Have Mercy on the Working Man
Music video ( edit ) Jack Cole directed the song 's music video . In the book Country Music Culture : From Hard Times to Heaven , Curtis W. Ellison wrote that
the song 's music video `` confronted a litany of personal oppressions attributed to government policy '' that coincided with Bill Clinton 's presidential
campaign . Chart performance ( edit ) `` Lord Have Mercy on the Working Man '' spent 20 weeks on the Billboard Hot Country Singles & Tracks ( now Hot Country
Songs ) charts in 1992 , peaking at number 5 . The song also reached number 10 on the Canadian RPM Country Tracks charts . Chart ( 1992 ) Peak position Canada
Country Tracks ( RPM ) 10 US Hot Country Songs ( Billboard ) 5 References ( edit ) ^ Jump up to : T-R-O-U-B-L-E ( cassette insert ) . Travis Tritt . Warner
Bros. Records . 1992 . 45048 . Jump up ^ Hurst , Jack ( 13 August 1992 ) . `` Satellite show Travis Tritt to launch new album from Park West '' . Chicago
Tribune . Retrieved 28 August 2009 .
</item 11>

<item 12>
Lord Have Mercy on the Working Man
Chicago Tribune . Retrieved 28 August 2009 . ^ Jump up to : Whitburn , Joel ( 2006 ) . The Billboard Book of Top 40 Country Hits ( 2 ed . ) . Billboard Books .
p. 353 . ISBN 0 - 8230 - 8291 - 1 . Jump up ^ Walker , Teresa M. ( 4 September 1992 ) . `` Travis Tritt 's rockin ' country '' . Gainesville Sun . Archived from
the original on 12 July 2012 . Retrieved 28 August 2009 . Jump up ^ Larsen , Dave ( 18 September 1992 ) . `` Recordings on review '' . Dayton Daily News .
Retrieved 28 August 2009 . Jump up ^ Nash , Alanna ( 4 September 1992 ) . `` T-R-O-U-B-L-E in mind '' . Entertainment Weekly . Retrieved 28 August 2009 . Jump
up ^ Billboard , August 15 , 1992 Jump up ^ Ellison , Curtis W.
</item 12>

<item 13>
God Save the Queen
Dr Henry Carey : Scholes refutes this attribution : first on the grounds that Carey himself never made such a claim ; second , when the claim was made by Carey
's son ( in 1795 ) , it was in support of a request for a pension from the British Government ; and third , the younger Carey claimed that his father , who died
in 1743 , had written parts of the song in 1745 . It has also been claimed that the work was first publicly performed by Carey during a dinner in 1740 in honour
of Admiral Edward `` Grog '' Vernon , who had captured the Spanish harbour of Porto Bello ( then in Gran Colombia , now in Panamá ) during the War of Jenkins '
Ear . Scholes recommends the attribution `` traditional '' or `` traditional ; earliest known version by John Bull ( 1562 -- 1628 ) '' . The English Hymnal (
musical editor Ralph Vaughan Williams ) gives no attribution , stating merely `` 17th or 18th cent . '' Original lyrics ( edit ) God save great George our king
God save our noble king , God save the king !
</item 13>

<item 14>
God Save the Queen
Carl Maria von Weber uses the `` God Save the King '' theme at the end of his `` Jubel Overture '' Giuseppe Verdi included `` God Save the Queen '' in his ``
Inno delle nazioni '' ( Hymn of the Nations ) , composed for the London 1862 International Exhibition . Benjamin Britten arranged `` God Save the Queen '' in
1961 for the Leeds Festival . This version has been programmed several times at the Last Night of the Proms . Charles Ives wrote Variations on `` America '' for
organ in 1891 at age seventeen . It included a polytonal section in three simultaneous keys , though this was omitted from performances at his father 's request
, because `` it made the boys laugh out loud '' . Ives was fond of the rapid pedal line in the final variation , which he said was `` almost as much fun as
playing baseball '' . The piece was not published until 1949 ; the final version includes an introduction , seven variations and a polytonal interlude . The
piece was adapted for orchestra in 1963 by William Schuman .
</item 14>

<item 15>
God Save the Queen
He also points to several pieces by Henry Purcell , one of which includes the opening notes of the modern tune , setting the words `` God Save the King '' .
Nineteenth - century scholars and commentators mention the widespread belief that an old Scots carol , `` Remember O Thou Man '' was the source of the tune .
The first published version of what is almost the present tune appeared in 1744 in Thesaurus Musicus . The 1744 version of the song was popularised in Scotland
and England the following year , with the landing of Charles Edward Stuart and was published in The Gentleman 's Magazine ( see illustration above ) . This
manuscript has the tune depart from that which is used today at several points , one as early as the first bar , but is otherwise clearly a strong relative of
the contemporary anthem . It was recorded as being sung in London theatres in 1745 , with , for example , Thomas Arne writing a setting of the tune for the
Drury Lane Theatre . Scholes ' analysis includes mention of `` untenable '' and `` doubtful '' claims , as well as `` an American misattribution '' .
</item 15>

<item 16>
Lord Have Mercy on the Working Man
( 1995 ) . Country Music Culture : From Hard Times to Heaven . Univ . Press of Mississippi . p. 233 . ISBN 0 - 87805 - 722 - 6 . Retrieved 28 August 2009 . Jump
up ^ `` Top RPM Country Tracks : Issue 1864 . '' RPM . Library and Archives Canada . November 28 , 1992 . Retrieved August 15 , 2013 . Jump up ^ `` Travis Tritt
Chart History ( Hot Country Songs ) '' . Billboard . External links ( edit ) Lyrics of this song at MetroLyrics ( hide ) Travis Tritt singles Country Club ``
Country Club '' `` Help Me Hold On '' `` I 'm Gonna Be Somebody '' `` Put Some Drive in Your Country '' `` Drift Off to Dream '' It 's All About to Change ``
Here 's a Quarter ( Call Someone Who Cares ) '' `` Anymore '' `` The Whiskey Ai n't Workin ' '' ( With Marty Stuart ) `` Nothing Short of Dying '' T-R-O-U-B-L-E
`` Lord Have Mercy on the Working Man '' ``
</item 16>

<item 17>
God Save the Queen
The first music proper , a performance of the National Anthem was programmed by Christopher Strachey on the Mark II Manchester Electronic Computer at same venue
, in 1951 . Later that year , short extracts of three pieces , the first being the National Anthem , were recorded there by a BBC outside broadcasting unit :
the other pieces being `` Ba Ba Black Sheep , and `` In the Mood '' . Researchers at the University of Canterbury , Christchurch restored the acetate master
disc in 2016 and the results may be heard on Soundcloud . Reception ( edit ) The philosopher and reformer Jeremy Bentham praised `` God Save the King '' in 1796
: `` the melody recommending itself by beauty to the most polished ears , and by its simplicity to the rudest ear . A song of this complexion , implanted by the
habit of half a century in the mass of popular sentiment , can not be refused a place in the inventory of the national blessings . '' Ludwig van Beethoven wrote
`` I have to show the English a little of what a blessing ' God Save the King ' is '' . Alex Marshall , the British author of Republic or Death !
</item 17>

<item 18>
Lord Have Mercy on the Working Man
Lord Have Mercy on the Working Man - wikipedia Lord Have Mercy on the Working Man Jump to : navigation , search `` Lord Have Mercy on the Working Man '' Single
by Travis Tritt from the album T-R-O-U-B-L-E B - side `` Lord Have Mercy on the Working Man '' ( album version ) Released August 10 , 1992 Format CD single
Genre Country Length 4 : 55 ( album version ) Label Warner Bros. Nashville Songwriter ( s ) Kostas Producer ( s ) Gregg Brown Travis Tritt singles chronology ``
Nothing Short of Dying '' ( 1992 ) `` Lord Have Mercy on the Working Man '' ( 1992 ) `` Can I Trust You with My Heart '' ( 1992 ) `` Nothing Short of Dying '' (
1992 ) ' `` Lord Have Mercy on the Working Man '' ' ( 1992 ) `` Can I Trust You with My Heart '' ( 1992 ) `` Lord Have Mercy on the Working Man '' is a song
written by Kostas and recorded by American country music singer Travis Tritt .
</item 18>

<item 19>
God Save the Queen
78 ( 1842 ) . Gaetano Donizetti used this anthem in his opera `` Roberto Devereux '' . Joachim Raff used this anthem in his Jubelouverture , Opus 103 ( 1864 )
dedicated to Adolf , Herzog von Nassau , on the 25th anniversary of his reign . Gioachino Rossini used this anthem in the last scene of his `` Il viaggio a
Reims '' , when all the characters , coming from many different European countries , sing a song which recalls their own homeland . Lord Sidney , bass , sings
`` Della real pianta '' on the notes of `` God Save the King '' . Samuel Ramey used to interpolate a spectacular virtuoso cadenza at the end of the song .
Fernando Sor used the anthem in his 12 Studies , Op. 6 : No. 10 in C Major in the section marked ' Maestoso . ' Arthur Sullivan quotes the anthem at the end of
his ballet Victoria and Merrie England .
</item 19>

<item 20>
Lord Have Mercy on the Working Man
Ai n't Country '' My Honky Tonk History `` The Girl 's Gone Wild '' `` What Say You '' ( with John Mellencamp ) `` I See Me '' The Storm `` You Never Take Me
Dancing '' `` Something Stronger Than Me '' The Calm After . `` Sometimes Love Just Ai n't Enough '' ( With Tyler Reese ) Other songs `` This One 's Gonna Hurt
You ( For a Long , Long Time ) '' ( with Marty Stuart ) `` Take It Easy '' `` The Devil Comes Back to Georgia '' ( With Mark O'Connor , Charlie Daniels , Johnny
Cash , and Marty Stuart ) `` Honky Tonkin 's What I Do Best '' ( With Marty Stuart ) `` Hope '' `` Here 's Your Sign ( Get the Picture ) '' ( With Bill Engvall
) `` Same Old Train '' `` Out of Control Raging Fire '' ( with Patty Loveless ) `` Southern Boy '' ( with Charlie Daniels ) `` Bible Belt '' ( with Little Feat
) `` Move It On Over '' `` Lonesome , On'ry and Mean '' Retrieved from `` https://en.wikipedia.org/w/index.
</item 20>
=== END ITEM id=ecbed00c5aaba378 ===

=== ITEM id=4ccd021d4d364dd5 ===
Gold sentences and facts:
Sentence 0: The Cylinder 's text has traditionally been seen by biblical scholars as corroborative evidence of Cyrus ' policy of the repatriation of the Jewish people following their Babylonian captivity ( an act that the Book of Ezra attributes to Cyrus ) , as the text refers to the restoration of cult sanctuaries and repatriation of deported peoples . This interpretation has been disputed , as the text identifies only Mesopotamian sanctuaries , and makes no mention of Jews , Jerusalem , or Judea . The Cylinder has also been referred to by Mohammad Reza Pahlavi , the last Shah of Iran as the first declaration of universal human rights , a view rejected by some historians as anachronistic and a misunderstanding of the Cylinder 's generic nature as a typical statement made by a new monarch at the beginning of his reign . Neil MacGregor , Director of the British Museum , has stated that the cylinder was `` the first attempt we know about running a society , a state with different nationalities and faiths -- a new kind of statecraft . '' It was adopted as a national symbol of Iran by the Imperial State which put it on display in Tehran in 1971 to commemorate 2,500 year celebration of the Persian Empire . On October 14 , the Mohammad Reza Shah 's sister , Princess Ashraf Pahlavi , presented the United Nations Secretary General U Thant with a replica of the Cylinder . The princess asserted that `` the heritage of Cyrus was the heritage of human understanding , tolerance , courage , compassion and , above all , human liberty '' .
  Fact 0.0: The Cylinder's text has traditionally been seen by biblical scholars as corroborative evidence of Cyrus' policy of repatriating the Jewish people after their Babylonian captivity.
  Fact 0.1: The Book of Ezra attributes the repatriation of the Jewish people after their Babylonian captivity to Cyrus.
  Fact 0.2: The Cylinder's text refers to the restoration of cult sanctuaries.
  Fact 0.3: The Cylinder's text refers to the repatriation of deported peoples.
  Fact 0.4: The interpretation of the Cylinder's text as evidence of Cyrus' repatriation policy has been disputed.
  Fact 0.5: The Cylinder's text identifies only Mesopotamian sanctuaries.
  Fact 0.6: The Cylinder's text makes no mention of Jews, Jerusalem, or Judea.
  Fact 0.7: Mohammad Reza Pahlavi, the last Shah of Iran, referred to the Cylinder as the first declaration of universal human rights.
  Fact 0.8: Some historians reject the view that the Cylinder is the first declaration of universal human rights.
  Fact 0.9: Some historians consider the view that the Cylinder is the first declaration of universal human rights anachronistic.
  Fact 0.10: Some historians consider the view that the Cylinder is the first declaration of universal human rights a misunderstanding of the Cylinder's generic nature.
  Fact 0.11: The Cylinder is a typical statement made by a new monarch at the beginning of his reign.
  Fact 0.12: Neil MacGregor, Director of the British Museum, has stated that the Cylinder was "the first attempt we know about running a society, a state with different nationalities and faiths -- a new kind of statecraft."
  Fact 0.13: The Imperial State of Iran adopted the Cylinder as a national symbol of Iran.
  Fact 0.14: The Imperial State put the Cylinder on display in Tehran in 1971.
  Fact 0.15: The 1971 display in Tehran commemorated the 2,500 year celebration of the Persian Empire.
  Fact 0.16: On October 14, Princess Ashraf Pahlavi, the sister of Mohammad Reza Shah, presented United Nations Secretary General U Thant with a replica of the Cylinder.
  Fact 0.17: Princess Ashraf Pahlavi asserted that "the heritage of Cyrus was the heritage of human understanding, tolerance, courage, compassion and, above all, human liberty."

Retrieved items:
<item 1>
United States Bill of Rights
In an FBI sting operation , it was recovered in 2003 . The copy retained by the First Congress has been on display ( along with the Constitution and the
Declaration of Independence ) in the Rotunda for the Charters of Freedom room at the National Archives Building in Washington , D.C. since December 13 , 1952 .
After fifty years on display , signs of deterioration in the casing were noted , while the documents themselves appeared to be well preserved . Accordingly ,
the casing was updated and the Rotunda rededicated on September 17 , 2003 . In his dedicatory remarks , President George W. Bush stated , `` The true ( American
) revolution was not to defy one earthly power , but to declare principles that stand above every earthly power -- the equality of each person before God , and
the responsibility of government to secure the rights of all . '' In 1941 , President Franklin D. Roosevelt declared December 15 to be Bill of Rights Day ,
commemorating the 150th anniversary of the ratification of the Bill of Rights .
</item 1>

<item 2>
United States Bill of Rights
Several sought to protect individual personal rights by limiting various Constitutional powers of Congress . Like Washington , Madison urged Congress to keep
the revision to the Constitution `` a moderate one '' , limited to protecting individual rights . Madison was deeply read in the history of government and used
a range of sources in composing the amendments . The English Magna Carta of 1215 inspired the right to petition and to trial by jury , for example , while the
English Bill of Rights of 1689 provided an early precedent for the right to keep and bear arms ( although this applied only to Protestants ) and prohibited
cruel and unusual punishment . The greatest influence on Madison 's text , however , was existing state constitutions . Many of his amendments , including his
proposed new preamble , were based on the Virginia Declaration of Rights drafted by Anti-Federalist George Mason in 1776 . To reduce future opposition to
ratification , Madison also looked for recommendations shared by many states . He did provide one , however , that no state had requested : `` No state shall
violate the equal rights of conscience , or the freedom of the press , or the trial by jury in criminal cases . ''
</item 2>

<item 3>
United States Bill of Rights
wikipedia.org/w/index.php?title=United_States_Bill_of_Rights&oldid=838149973 '' Categories : 1st United States Congress 1791 in American politics 1791 in
American law Amendments to the United States Constitution American Enlightenment George Mason History of the United States ( 1789 -- 1849 ) James Madison
National human rights instruments Official documents of the United States Presidency of George Washington United States Constitution Hidden categories :
Subscription required using via Pages containing links to subscription - only content Wikipedia indefinitely semi-protected pages Wikipedia indefinitely move -
protected pages Good articles Use mdy dates from January 2017 Articles containing potentially dated statements from 2016 All articles containing potentially
dated statements Articles with Encyclopædia Britannica links Articles with Project Gutenberg links Articles with LibriVox links Wikipedia articles with VIAF
identifiers Wikipedia articles with LCCN identifiers Wikipedia articles with GND identifiers Talk View source Contents About Wikipedia Wikibooks Wikiquote
Wikisource Languages Azərbaycanca Беларуская Български Català Čeština Deutsch Eesti Ελληνικά Español Esperanto فارسی Français
</item 3>

<item 4>
Fundamental rights in India
They are covered in Part III ( Articles 12 to 35 ) of Indian constitution . Contents ( hide ) 1 Genesis 2 Significance and characteristics 3 Right to equality 4
Right to freedom 5 Right against exploitation 6 Right to freedom of religion 7 Right to life 8 Cultural and Educational rights 9 Right to constitutional
remedies 10 Right to Privacy 11 Critical analysis 12 Amendments 13 Fundamental rights not sacrosanct 13.1 Validity of Article 31B 13.2 Amendment to Article 31C
13.3 Right to property 13.4 Right to education 14 See also 15 References 16 Footnotes Genesis ( edit ) The development of constitutionally guaranteed
fundamental human rights in India was inspired by historical examples such as England 's Bill of Rights ( 1689 ) , the United States Bill of Rights ( approved
on 17 September 1787 , final ratification on 15 December 1791 ) and France 's Declaration of the Rights of Man ( created during the revolution of 1789 , and
ratified on 26 August 1789 ) .
</item 4>

<item 5>
Fundamental rights in India
A notable development during that period having significant effect on the Indian constitution took place on 10 December 1948 when the United Nations General
Assembly adopted the Universal Declaration of Human Rights and called upon all member states to adopt these rights in their respective constitutions . The
fundamental rights were included in the First Draft Constitution ( February 1948 ) , the Second Draft Constitution ( 17 October 1948 ) and final Third Draft
Constitution ( 26 November 1949 ) , prepared by the Drafting Committee . Significance and characteristics ( edit ) The fundamental rights were included in the
constitution because they were considered essential for the development of the personality of every individual and to preserve human dignity . The writers of
the constitution regarded democracy of no avail if civil liberties , like freedom of speech and religion were not recognised and protected by the State .
According to them , `` democracy '' is , in essence , a government by opinion and therefore , the means of formulating public opinion should be secured to the
people of a democratic nation . For this purpose , the constitution guaranteed to all the citizens of India the freedom of speech and expression and various
other freedoms in the form of the fundamental rights .
</item 5>

<item 6>
Cyrus Cylinder
The Cylinder has also been referred to by Mohammad Reza Pahlavi , the last Shah of Iran as the first declaration of universal human rights , a view rejected by
some historians as anachronistic and a misunderstanding of the Cylinder 's generic nature as a typical statement made by a new monarch at the beginning of his
reign . Neil MacGregor , Director of the British Museum , has stated that the cylinder was `` the first attempt we know about running a society , a state with
different nationalities and faiths -- a new kind of statecraft . '' It was adopted as a national symbol of Iran by the Imperial State which put it on display in
Tehran in 1971 to commemorate 2,500 year celebration of the Persian Empire . On October 14 , the Mohammad Reza Shah 's sister , Princess Ashraf Pahlavi ,
presented the United Nations Secretary General U Thant with a replica of the Cylinder . The princess asserted that `` the heritage of Cyrus was the heritage of
human understanding , tolerance , courage , compassion and , above all , human liberty '' .
</item 6>

<item 7>
United States Bill of Rights
`` American Indians and the Constitution '' . Encyclopedia of the American Constitution . -- via HighBeam Research ( subscription required ) . Retrieved July 16
, 2013 . Jump up ^ `` Primary Documents in American History '' , Library of Congress ^ Jump up to : Jeffrey Jowell and Jonathan Cooper ( 2002 ) . Understanding
Human Rights Principles . Oxford and Portland , Oregon : Hart Publishing . p. 180 . ISBN 9781847313157 . Retrieved 16 March 2017 . ^ Jump up to : Loveland , Ian
( 2002 ) . `` Chapter 18 -- Human Rights I : Traditional Perspectives '' . Constitutional Law , Administrative Law , and Human Rights : A Critical Introduction
( Seventh ed . ) . London : Oxford University Press . p. 559 . ISBN 9780198709039 . Retrieved 16 March 2017 . ^ Jump up to : Jayawickrama , Nihal ( 2002 ) . The
Judicial Application of Human Rights Law : National , Regional and International Jurisprudence . Cambridge : Cambridge University Press . p.
</item 7>

<item 8>
United States Bill of Rights
Bordewich , Fergus M. The First Congress : How James Madison , George Washington , and a Group of Extraordinary Men Invented the Government ( 2016 ) on 1789 --
1791 . Cogan , Neil H. ( 2015 ) . The Complete Bill of Rights : The Drafts , Debates , Sources , and Origins . Second edition . New York : Oxford University
Press . Schwartz , Bernard ( 1992 ) . The great rights of mankind : a history of the American Bill of Rights . Rowman & Littlefield . ISBN 978 - 0 - 945612 - 28
- 5 -- via Google Books . Smith , Rich ( 2007 ) . The Bill of Rights : Defining Our Freedoms . ABDO . ISBN 978 - 1 - 59928 - 913 - 7 -- via Google Books . Stair
, Nancy L. ( 2003 ) . The Bill of Rights : a primary source investigation into the first ten amendments of the Constitution . The Rosen Publishing Group . p. 53
.
</item 8>

<item 9>
Cyrus Cylinder
121 ( author unknown ) ; Jump up ^ Damien Kingsbury , Human Rights in Asia : A Reassessment of the Asian Values Debate ( Macmillan , 2008 ) page 21 ; Sabine C.
Carey , The Politics of Human Rights : The Quest for Dignity ( 2010 ) p 19 ; Paul Gordon Lauren , The Evolution of International Human Rights ( 2003 ) Page 11 ;
Willem Adriaan Veenhoven , Case Studies on Human Rights and Fundamental Freedoms : A World Survey : Volume 1 ( 1975 ) Page 244 Jump up ^ Decolonisation ,
Globalisation : Language - in - Education Policy and Practice , Peter W. Martin , p. 99 Jump up ^ Talbott , W.J. Which Rights Should be Universal ? , p. 40 .
Oxford University Press US , 2005 . ISBN 978 - 0 - 19 - 517347 - 5 Jump up ^ Abtahi , pp. 1 -- 38 . Jump up ^ Cited in Shabani , p.
</item 9>

<item 10>
Cyrus Cylinder
Pahlavi Iranian government 's view ( edit ) Cyrus Cylinder at the center of the official emblem of 2,500 year celebration of the Persian Empire at Pahlavi
Iranian imperial era The Cyrus Cylinder was dubbed the `` first declaration of human rights '' by the pre-Revolution Iranian government , a reading prominently
advanced by Shah Mohammed Reza Pahlavi , in a 1967 book , The White Revolution of Iran . The Shah identified Cyrus as a key figure in government ideology and
associated his government with the Achaemenids . He wrote that `` the history of our empire began with the famous declaration of Cyrus , which , for its
advocacy of humane principles , justice and liberty , must be considered one of the most remarkable documents in the history of mankind . '' The Shah described
Cyrus as the first ruler in history to give his subjects `` freedom of opinion and other basic rights '' . In 1968 , the Shah opened the first United Nations
Conference on Human Rights in Tehran by saying that the Cyrus Cylinder was the precursor to the modern Universal Declaration of Human Rights .
</item 10>
=== END ITEM id=4ccd021d4d364dd5 ===

=== ITEM id=6ad2cd70c29ef47b ===
Gold sentences and facts:
Sentence 0: The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association ( NBA ) . The regular season began on October 17 , 2017 , earlier than previous seasons to reduce the number of `` back - to - back '' games teams are scheduled to play , with the 2017 Eastern Conference champion ( and Finals runner -- up ) Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland , Ohio Christmas games were played on December 25 , 2017 . The 2018 NBA All - Star Game was played on February 18 , 2018 , at the Staples Center in Los Angeles , California . LeBron James of the Cleveland Cavaliers was named the All - Star Game Most Valuable Player . The regular season ended on April 11 , 2018 and the playoffs began on April 14 , 2018 .
  Fact 0.0: The 2017-18 NBA season is the 72nd season of the National Basketball Association (NBA).
  Fact 0.1: The 2017-18 NBA regular season began on October 17, 2017.
  Fact 0.2: The 2017-18 NBA regular season began earlier than previous seasons.
  Fact 0.3: The earlier start of the 2017-18 season was meant to reduce the number of 'back-to-back' games teams are scheduled to play.
  Fact 0.4: The 2017 Eastern Conference champion Cleveland Cavaliers, who were also Finals runner-up, hosted a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio.
  Fact 0.5: Christmas games were played on December 25, 2017.
  Fact 0.6: The 2018 NBA All-Star Game was played on February 18, 2018.
  Fact 0.7: The 2018 NBA All-Star Game was played at the Staples Center in Los Angeles, California.
  Fact 0.8: LeBron James of the Cleveland Cavaliers was named the All-Star Game Most Valuable Player.
  Fact 0.9: The 2017-18 NBA regular season ended on April 11, 2018.
  Fact 0.10: The 2017-18 NBA playoffs began on April 14, 2018.
Sentence 1: 2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17 , 2017 -- April 11 , 2018 April 14 -- May 28 , 2018 ( Playoffs ) May 31 -- June 17 , 2018 ( Finals ) Number of games 82 Number of teams 30 TV partner ( s ) ABC , TNT , ESPN , NBA TV Draft Top draft pick Markelle Fultz Picked by Philadelphia 76ers Regular season Top seed Houston Rockets Top scorer James Harden ( Houston ) Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
  Fact 1.0: The league of the 2017-18 NBA season is the National Basketball Association.
  Fact 1.1: The sport of the 2017-18 NBA season is basketball.
  Fact 1.2: The 2017-18 NBA regular season ran from October 17, 2017 to April 11, 2018.
  Fact 1.3: The 2017-18 NBA playoffs ran from April 14 to May 28, 2018.
  Fact 1.4: The 2017-18 NBA Finals ran from May 31 to June 17, 2018.
  Fact 1.5: The 2017-18 NBA season had 82 games.
  Fact 1.6: The 2017-18 NBA season had 30 teams.
  Fact 1.7: ABC, TNT, ESPN and NBA TV were the TV partners of the 2017-18 NBA season.
  Fact 1.8: Markelle Fultz was the top draft pick, picked by the Philadelphia 76ers.
  Fact 1.9: The Houston Rockets were the top seed in the 2017-18 NBA regular season.
  Fact 1.10: James Harden of the Houston Rockets was the top scorer of the 2017-18 NBA season.
  Fact 1.11: The 2016-17 season is the season before the 2017-18 NBA season.
  Fact 1.12: The 2018-19 season is the season after the 2017-18 NBA season.

Retrieved items:
<item 1>
2017–18 NBA season
On March 22 , 2018 , the Charlotte Hornets beat the Memphis Grizzlies with a margin of 61 points , the most in the last 20 years . It was also a Hornets
franchise record , the final scores were 140 - 79 . On March 30 , 2018 , LeBron James broke Michael Jordan 's record for consecutive games with at least 10
points . James scored in double digits for 867 consecutive games and finished the game with 27 . On the same game , he also tied Kobe Bryant 's record for
third-most 20 - point games in NBA history with 941 . On April 4 , 2018 The Milwaukee Bucks became the eighth and final eastern conference team to clinch a
playoff berth. . That the same day , Wayne Ellington of the Miami Heat made his 207th three - pointer of the season as a reserve , setting an NBA record for the
most three - pointers made in a season by a player off the bench . The previous record of 206 three - pointers was set by Eric Gordon last year .
</item 1>

<item 2>
2017–18 NBA season
573 18.0 82 9 Denver Nuggets 46 36 . 561 19.0 82 10 Los Angeles Clippers 42 40 . 512 23.0 82 11 Los Angeles Lakers 35 47 . 427 30.0 82 12 Sacramento Kings 27 55
. 329 38.0 82 13 Dallas Mavericks 24 58 . 293 41.0 82 14 Memphis Grizzlies 22 60 . 268 43.0 82 15 Phoenix Suns 21 61 . 256 44.0 82 Notes z -- Clinched home
court advantage for the entire playoffs c -- Clinched home court advantage for the conference playoffs y -- Clinched division title x -- Clinched playoff spot *
-- Division leader Tiebreakers ( edit ) Eastern Conference Miami clinched # 6 seed over Milwaukee based on head - to - head sweep ( 3 -- 0 ) .
</item 2>

<item 3>
2017–18 NBA season
The regular season started eight days earlier than the previous season . This move by the NBA aims for fewer `` back - to - back '' games , even fewer than the
previous season which had already reached an all - time low to help address teams that are `` resting '' their superstars . The NBA decreased the maximum number
of timeouts in a regulation game from 18 to 14 . The three team timeouts during the last two minutes of the game were also decreased to two per team in the last
three minutes to improve the flow and pace of the game . The trade deadline was moved from four days after the NBA All - Star Game to ten days before it , so
teams can settle their rosters before the All - Star break . Free - throw shooters will be assessed a delay - of - game violation if they venture outside of the
three - point line in between attempts . The NBA also added two - way contracted players , signifying an increasing partnership between the NBA and the newly
branded NBA G League . Referees can now assess dangerous closeouts of defenders to jump shooters with little space to land for a technical or a flagrant foul .
</item 3>

<item 4>
2017–18 NBA season
Denver Minnesota Oklahoma City Portland Utah Pacific Golden State L.A. Clippers L.A. Lakers Phoenix Sacramento Southwest Dallas Houston Memphis New Orleans San
Antonio National Basketball Association Eastern Conference Atlantic Boston Celtics Brooklyn Nets New York Knicks Philadelphia 76ers Toronto Raptors Central
Chicago Bulls Cleveland Cavaliers Detroit Pistons Indiana Pacers Milwaukee Bucks Southeast Atlanta Hawks Charlotte Hornets Miami Heat Orlando Magic Washington
Wizards Western Conference Northwest Denver Nuggets Minnesota Timberwolves Oklahoma City Thunder Portland Trail Blazers Utah Jazz Pacific Golden State Warriors
Los Angeles Clippers Los Angeles Lakers Phoenix Suns Sacramento Kings Southwest Dallas Mavericks Houston Rockets Memphis Grizzlies New Orleans Pelicans San
Antonio Spurs Annual events Draft Eligibility Summer League Christmas Day All - Star Weekend Game Global Games Africa 2015 ,
</item 4>

<item 5>
2017–18 NBA season
Media ( edit ) This is the second season of the current nine - year contracts with ABC , ESPN , TNT , and NBA TV . The Chicago Bulls experienced a mid-season
change in their broadcast partner due to the Cumulus Media Chapter 11 bankruptcy filing nulling and voiding many broadcasting agreements . The team 's games
moved from Cumulus 's WLS to Entercom 's WSCR on February 3 , 2018 . Uniforms ( edit ) Nike is the official on - court apparel provider beginning with the 2017
-- 18 season . During this time , each team will be provided with four different jersey apparel that will be displayed throughout the seasons : the ``
Association Edition '' , `` Icon Edition '' , `` Statement Edition '' ( tentatively called the `` Athlete 's Mindset Edition '' ) , and `` City Edition '' (
tentatively called the `` Community Edition '' ) jerseys will replace the more typical home and road jersey ideas with alternatives also being included every
now and then as well . In addition to those jerseys , eight teams will also be provided a `` Classic Edition '' jersey to commemorate some of their past designs
throughout the season .
</item 5>

<item 6>
2017–18 NBA season
-- 57 1957 -- 58 1958 -- 59 1960s 1959 -- 60 1960 -- 61 1961 -- 62 1962 -- 63 1963 -- 64 1964 -- 65 1965 -- 66 1966 -- 67 1967 -- 68 1968 -- 69 1970s 1969 -- 70
1970 -- 71 1971 -- 72 1972 -- 73 1973 -- 74 1974 -- 75 1975 -- 76 1976 -- 77 1977 -- 78 1978 -- 79 1980s 1979 -- 80 1980 -- 81 1981 -- 82 1982 -- 83 1983 -- 84
1984 -- 85 1985 -- 86 1986 -- 87 1987 -- 88 1988 -- 89 1990s 1989 -- 90 1990 -- 91 1991 -- 92 1992 -- 93 1993 -- 94 1994 -- 95
</item 6>

<item 7>
2017–18 NBA season
1 Tiebreakers 3.2 International games 4 Playoffs 4.1 Bracket 5 Statistics 5.1 Individual statistic leaders 5.2 Individual game highs 5.3 Team statistic leaders
6 Awards 6.1 Players of the Week 6.2 Players of the Month 6.3 Rookies of the Month 6.4 Coaches of the Month 7 Arenas 8 Media 9 Uniforms 9.1 Uniform sponsorships
10 Notable occurrences 11 See also 12 References 13 External links Transactions ( edit ) Main article : List of 2017 -- 18 NBA season transactions Retirement (
edit ) On July 17 , 2017 , Paul Pierce signed a ceremonial contract with the Boston Celtics and officially retired as a Celtic after playing 19 seasons and
winning one championship with the Celtics in 2008 . On July 19 , 2017 , James Jones was announced to be the vice president of basketball operations for the
Phoenix Suns , which signified his retirement after playing 14 seasons and winning two championships with the Miami Heat in 2012 and 2013 and one championship
with the Cleveland Cavaliers in 2016 .
</item 7>

<item 8>
2017–18 NBA season
2017 -- 18 NBA season - wikipedia 2017 -- 18 NBA season Jump to : navigation , search 2017 -- 18 NBA season League National Basketball Association Sport
Basketball Duration October 17 , 2017 -- April 11 , 2018 April 14 -- May 28 , 2018 ( Playoffs ) May 31 -- June 17 , 2018 ( Finals ) Number of games 82 Number of
teams 30 TV partner ( s ) ABC , TNT , ESPN , NBA TV Draft Top draft pick Markelle Fultz Picked by Philadelphia 76ers Regular season Top seed Houston Rockets Top
scorer James Harden ( Houston ) Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 → The 2017 -- 18 NBA season is the 72nd season of the National Basketball
Association ( NBA ) .
</item 8>

<item 9>
2017–18 NBA season
On December 16 , 2017 , Miami Heat head coach Erik Spoelstra surpassed Pat Riley for most wins in franchise history with his 455th career win . On December 18 ,
2017 , during halftime against the Golden State Warriors , the Los Angeles Lakers held a ceremony to retire both of Kobe Bryant 's jersey numbers in 8 and 24 .
That same day , the Naismith Basketball Hall of Fame updates the length for players , coaches , and referees eligible for entry into the Hall of Fame to
decrease by three years , allowing names like Steve Nash , Chauncey Billups , Ray Allen , and Jermaine O'Neal to potentially enter earlier than originally
expected . On December 25 , 2017 , in a win against the Cleveland Cavaliers , Draymond Green became the sixth player in NBA history to record a triple double on
Christmas Day . On January 1 , 2018 , DeMar DeRozan recorded the first 50 - point performance of the year against the Milwaukee Bucks . He also broke the
Toronto Raptors ' franchise record for points with 52 .
</item 9>

<item 10>
2017–18 NBA season
Lee won an NBA championship with the Golden State Warriors back in 2015 . On December 11 , 2017 , Matt Barnes announced his retirement from the NBA via
Instagram . Barnes won an NBA championship with the Golden State Warriors in June 2017 . On February 8 , 2018 , Caron Butler announced his retirement after 14
professional seasons . Butler won an NBA championship with the Dallas Mavericks in 2011 . On February 19 , 2018 , Tiago Splitter announced his retirement from
basketball due to a hip injury . Splitter won an NBA championship with the San Antonio Spurs in 2014 . In - season trades ( edit ) On November 17 , 2017 , the
Phoenix Suns traded Eric Bledsoe to the Milwaukee Bucks for Greg Monroe and two 2018 first - round draft picks . On December 7 , 2017 , the Philadelphia 76ers
traded Jahlil Okafor , Nik Stauskas , and a 2019 second - round draft pick to the Brooklyn Nets for veteran forward Trevor Booker .
</item 10>

<item 11>
2017–18 NBA season
92 1992 -- 93 1993 -- 94 1994 -- 95 1995 -- 96 1996 -- 97 1997 -- 98 1998 -- 99 2000s 1999 -- 00 2000 -- 01 2001 -- 02 2002 -- 03 2003 -- 04 2004 -- 05 2005 --
06 2006 -- 07 2007 -- 08 2008 -- 09 2010s 2009 -- 10 2010 -- 11 2011 -- 12 2012 -- 13 2013 -- 14 2014 -- 15 2015 -- 16 2016 -- 17 2017 -- 18 2018 -- 19 2017 --
18 NBA season by team Draft Summer League All - Star Game Playoffs Finals Transactions G League Eastern Atlantic Boston Brooklyn New York Philadelphia Toronto
Central Chicago Cleveland Detroit Indiana Milwaukee Southeast Atlanta Charlotte Miami Orlando Washington Western Northwest Denver Minnesota Oklahoma City
Portland Utah Pacific Golden State L.A. Clippers L.A.
</item 11>

<item 12>
2017–18 NBA season
`` D - League salaries , two - way contracts increase NBA Draft early entries '' . CollegeBasketballTalk . Retrieved September 20 , 2017 . Jump up ^ Mahoney ,
Brian . `` NBA referees can rule closeouts as flagrants or technical fouls '' . NBA.com . Retrieved September 22 , 2017 . Jump up ^ Bushnell , Henry . `` The
NBA is cracking down on dangerous Zaza-esque closeouts '' . sports.yahoo.com . Retrieved September 22 , 2017 . Jump up ^ Boone , Kyle ( September 22 , 2017 ) .
`` The NBA is finally cracking down on James Harden 's foul - drawing antics '' . CBSSports.com . Retrieved October 4 , 2017 . Jump up ^ `` NBA implementing '
Zaza Pachulia , ' ' James Harden ' rules '' . NBCSports.com . September 21 , 2017 . Retrieved October 4 , 2017 . Jump up ^ `` NBA Board Of Governors Approves
Changes To Draft Lottery System '' . NBA.com .
</item 12>

<item 13>
2017–18 NBA season
wikipedia.org/w/index.php?title=2017 -- 18_NBA_season&oldid = 838510904 '' Categories : 2017 -- 18 NBA season Hidden categories : Articles with hCards Official
website not in Wikidata Talk Contents About Wikipedia Беларуская ( тарашкевіца ) ‎ Deutsch Ελληνικά Español Français Italiano עברית Magyar 日本 語 Português
Русский Српски / srpski Suomi 中文 5 more Edit links This page was last edited on 27 April 2018 , at 13 : 45 . Text is available under the Creative Commons
Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a
registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 13>

<item 14>
2017–18 NBA season
NBA.com . Turner Sports Interactive , Inc . February 13 , 2016 . Retrieved June 21 , 2017 . Jump up ^ `` A first look at the NBA 's refreshed logo '' . NBA.com.
6 July 2017 . Retrieved 12 July 2017 . Jump up ^ Feldman , Dan . `` NBA moves up trade deadline , reduces timeouts '' . sports.yahoo.com . Yahoo ! Sports .
Retrieved 12 July 2017 . Jump up ^ Ward - Henninger , Colin . `` NBA moves trade deadline to before All - Star Game , reduces amount of timeouts '' .
CBSSports.com . CBS Sports . Retrieved 12 July 2017 . Jump up ^ Brown , Maury . `` NBA Makes Sweeping Pace - Of - Play Changes ; MLB Likely Next '' . Forbes.com
. Forbes . Retrieved 12 July 2017 . Jump up ^ Dauster , Rob ( April 27 , 2017 ) . `` D - League salaries , two - way contracts increase NBA Draft early entries
'' .
</item 14>

<item 15>
2017–18 NBA season
Africa 2017 Playoffs List Finals Champions History Predecessors BAA NBL ABA Merger Criticisms and controversies 2007 Tim Donaghy betting scandal Lockouts
Seasons Records regular season post-season All - Star Game Win - loss records Personalities Players Current rosters Foreign players Race and ethnicity First
overall draft picks Highest paid Retired numbers Banned or suspended NBPA Head coaches Current Player - coaches Champions Foreign coaches NBCA Owners Referees
Awards and honors Larry O'Brien Trophy NBA Awards NBA MVP Finals MVP All - Star Game MVP Hall of Fame Members NBA Silver Anniversary Team NBA 35th Anniversary
Team 50 Greatest Players Others Arenas Business Collective bargaining agreement Salary cap NBA Store Culture Cheerleading Mascots Dress code G League Midwest
Division Media TV NBA TV Rivalries Teams Defunct Expansion Relocated Timeline WNBA Basketball in the United States Category Portal 2017 -- 18 season Retrieved
from `` https://en.wikipedia.org/w/index.
</item 15>

<item 16>
2017–18 NBA season
The regular season began on October 17 , 2017 , earlier than previous seasons to reduce the number of `` back - to - back '' games teams are scheduled to play ,
with the 2017 Eastern Conference champion ( and Finals runner -- up ) Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in
Cleveland , Ohio Christmas games were played on December 25 , 2017 . The 2018 NBA All - Star Game was played on February 18 , 2018 , at the Staples Center in
Los Angeles , California . LeBron James of the Cleveland Cavaliers was named the All - Star Game Most Valuable Player . The regular season ended on April 11 ,
2018 and the playoffs began on April 14 , 2018 . Contents ( hide ) 1 Transactions 1.1 Retirement 1.2 In - season trades 1.3 Free agency 1.4 Coaching changes
1.4. 1 Off - season 1.4. 2 In - season 2 Preseason 2.1 International games 3 Regular season 3.1 By conference 3.1.
</item 16>

<item 17>
Game seven
NBA.com . Retrieved 2012 - 05 - 25 . Jump up ^ `` Minneapolis Makes One Last Title Run '' . NBA.com . Retrieved 2012 - 05 - 25 . Jump up ^ `` Nats Win First
Title of Shot - Clock Era '' . NBA.com . Retrieved 2012 - 05 - 25 . Jump up ^ `` Celtics Officially Launch Their Dynasty '' . NBA.com . Retrieved 2012 - 05 - 25
. Jump up ^ `` Hawks Force Game 7 , But Celtics Repeat '' . NBA.com . Retrieved 2012 - 05 - 25 . Jump up ^ `` Celtics , Lakers Work OT to Start Rivalry '' .
NBA.com . Retrieved 2012 - 05 - 25 . Jump up ^ `` Red Lights Cigar to Close Coaching Career '' . NBA.com . Retrieved 2012 - 05 - 25 . Jump up ^ `` West 's
Heroics Ca n't Deprive Russell of 11th Title '' . NBA.com .
</item 17>

<item 18>
2017–18 NBA season
NBA.com . September 28 , 2017 . Retrieved September 29 , 2017 . Jump up ^ Helin , Kurt ( September 28 , 2017 ) . `` NBA owners pass lottery reform , new rules
on resting players '' . ProBasketballTalk . Retrieved September 29 , 2017 . Jump up ^ `` No more East vs. West as NBA revamps All - Star Game format '' .
NBA.com . Retrieved October 3 , 2017 . Jump up ^ `` Boston Celtics ' Gordon Hayward suffers fractured ankle in season opener '' . NBA.com . Retrieved October 18
, 2017 . Jump up ^ `` Ben Simmons did something even LeBron ( or anyone else in NBA history ) has n't matched '' . Newsweek.com. 8 November 2017 . Retrieved
November 8 , 2017 . Jump up ^ `` Kings set record for most points scored before a starter scores vs. Thunder '' . clutchpoints.com . Retrieved November 8 , 2017
.
</item 18>

<item 19>
2017–18 NBA season
The Celtics won the game 114 − 103 . Playoffs ( edit ) Main article : 2018 NBA Playoffs The 2018 NBA Playoffs began on Saturday , April 14 , 2018 , ESPN will
air the 2018 Eastern Conference Finals and TNT will air the 2018 Western Conference Finals . The season will end with the 2018 NBA Finals which will begin on
May 31 , 2018 on ABC . Bracket ( edit ) First Round Conference Semifinals Conference Finals NBA Finals E1 Toronto * E8 Washington E4 Cleveland * E5 Indiana
Eastern Conference E3 Philadelphia E6 Miami * E3 Philadelphia 0 E2 Boston E7 Milwaukee W1 Houston * W8 Minnesota W1 Houston * 0 W4 Oklahoma City W5 Utah Western
Conference W3 Portland * 0 W6 New Orleans W6 New Orleans 0 W2 Golden State * 0 W2 Golden State * W7 San Antonio * Division winner Bold Series winner Italic Team
with home - court advantage This bracket : view talk edit Statistics ( edit ) Individual statistic leaders ( edit ) Category Player Team Statistic Points per
game James Harden Houston Rockets 30.
</item 19>

<item 20>
2017–18 NBA season
As of March 6 , 2018 , there are 21 NBA teams that had signed uniform sponsorship contracts : Atlanta Hawks : Sharecare Boston Celtics : General Electric
Brooklyn Nets : Infor Charlotte Hornets : LendingTree Cleveland Cavaliers : Goodyear Tire and Rubber Company Dallas Mavericks : 5Miles Denver Nuggets : Western
Union Detroit Pistons : Flagstar Bank Golden State Warriors : Rakuten Los Angeles Clippers : Bumble Los Angeles Lakers : Wish Miami Heat : Ultimate Software
Milwaukee Bucks : Harley - Davidson Minnesota Timberwolves : Fitbit New Orleans Pelicans : Zatarain 's New York Knicks : Squarespace Orlando Magic : The Walt
Disney Company Philadelphia 76ers : StubHub Sacramento Kings : Blue Diamond Growers Toronto Raptors : Sun Life Financial Utah Jazz : Qualtrics Nine who do not :
Chicago Bulls , Houston Rockets , Indiana Pacers , Memphis Grizzlies , Oklahoma City Thunder , Phoenix Suns , Portland Trail Blazers , San Antonio Spurs and
Washington Wizards . Notable occurrences ( edit ) On July 6 , 2017 , the NBA unveiled an update to its logo , featuring new typography and a modified color
scheme . The regular season started eight days earlier than the previous season .
</item 20>
=== END ITEM id=6ad2cd70c29ef47b ===

=== ITEM id=31e0ca6850caf564 ===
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
Following a hiatus due to the shoot of a WWE film , Maryse returned to WWE television on the June 27 episode of Raw , where she helped Miz to retain his
championship against Kane after she faked an ankle injury . After being drafted to Smackdown as part of the 2016 WWE draft which took place on July 19 , Ouellet
made her first appearance for the brand on July 26 , where she co-hosted a Miz TV segment along her husband before being interrupted by Randy Orton , who
challenged Miz to a non-title match , in which he was subsequently defeated . At Backlash , Maryse successfully helped Miz to retain the Intercontinental
Championship by spraying something at Dolph Ziggler whilst Miz distracted the referee . The following week , SmackDown General Manager Daniel Bryan announced a
rematch for the championship due Maryse 's interference at Backlash . On September 20 , Miz retained the championship over Ziggler .
</item 1>

<item 2>
Maryse Ouellet
She began appearing regularly for FWE , where she commentated during women 's matches . Return to WWE ( edit ) Managing the Miz ( 2016 -- present ) ( edit )
Maryse celebrating along The Miz after winning the Intercontinental Championship at a Raw event in April 2016 On April 4 , 2016 episode of Raw , the episode
after WrestleMania 32 , Maryse returned during a WWE Intercontinental Championship match between the champion Zack Ryder and her husband , The Miz . During the
match , Maryse slapped Ryder 's father , who was in the front row , in order to distract Ryder and allowed Miz to capture the championship for the fifth time ,
thus becoming his manager in the process , where the two then became an on - screen power couple . She formally re-introduced herself three days later on the
April 7 episode of SmackDown before once more helping Miz to retain his championship over Ryder . She then began to cut various promos with Miz as his host
during the `` Miz TV '' segments , while calling themselves the `` It '' Couple .
</item 2>

<item 3>
Maryse Ouellet
. TMZ . February 22 , 2014 . Retrieved March 21 , 2014 . Jump up ^ `` The Miz and Maryse are expecting their first child '' . Retrieved March 19 , 2018 . Jump
up ^ Waldman , Jon ( April 25 , 2009 ) . `` Smackdown : UK gets a strong episode of SD ! '' . Slam ! Sports . Canadian Online Explorer . Retrieved February 14 ,
2010 . Jump up ^ David , Stephens ( January 4 , 2010 ) . `` WWE Raw Results -- 1 / 4 / 10 '' . WrestleView . Retrieved April 9 , 2016 . Jump up ^ David ,
Stephens ( May 17 , 2010 ) . `` WWE Raw Results -- 5 / 17 / 10 '' . WrestleView . Retrieved April 9 , 2016 . Jump up ^ Tedesco , Mike ( December 26 , 2008 ) .
</item 3>

<item 4>
Maryse Ouellet
On September 20 , Miz retained the championship over Ziggler . On October 9 , at No Mercy Miz lost the Intercontinental Championship to Ziggler in a title vs
career match when Maryse was banned from the ringside along with The Spirit Squad ( Kenny and Mikey ) , who was contracted by her to help Miz , ending Miz 's
reign at 188 days . On November 8 episode of SmackDown , Maryse went on to speak in Miz 's name due Miz refuse to speak with Daniel Bryan . At that night ,
Maryse accepted Bryan 's offer to Miz face Ziggler the following week for the Intercontinental Championship in the 900th episode of SmackDown . Later that night
, Bryan would state on Talking Smack that if Ziggler successfully retains his championship , The Miz and Maryse would be traded to Raw for someone else . On
November 15 at the 900th episode of SmackDown , Maryse helped Miz to win the championship for the sixth time and also retain it at Survivor Series against Sami
Zayn .
</item 4>

<item 5>
Maryse Ouellet
On the January 23 , 2009 episode of SmackDown , Maryse returned and sat at ringside commentating during a Divas ' tag team match . She returned to in - ring
action on February 20 , teaming with Michelle McCool in a win against Maria and Eve Torres , where she pinned Torres . Maryse wrestling during the WrestleMania
XXV event in April 2009 Maryse made her first appearance on Raw on March 2 , as a commentator for a match involving the WWE Women 's Champion Melina , with
Maryse attacking her after the match . The following week , Maryse made her in - ring debut on Raw in a champion vs champion lumberjill match , which she
defeated Melina . The rivalry extended to a tag team match on SmackDown on March 13 , where Melina and Maria defeated McCool and Maryse . On March 27 episode of
SmackDown , Maryse made her first championship defense , losing by disqualification after the returning Gail Kim attacked Maryse and McCool , and thus retained
the championship .
</item 5>

<item 6>
Maryse Ouellet
Maryse Ouellet - wikipedia Maryse Ouellet Jump to : navigation , search Maryse Ouellet Ouellet in April 2016 Birth name Maryse Ouellet ( 1983 - 01 - 21 )
January 21 , 1983 ( age 35 ) Montréal , Quebec , Canada Residence Austin , Texas , United States Spouse ( s ) The Miz ( m . 2014 ) Children Professional
wrestling career Ring name ( s ) Maryse Billed height 5 ft 8 in ( 1.73 m ) Billed weight 116 lb ( 53 kg ) Billed from Montreal , Quebec , Canada Trained by Al
Snow Dave Finlay Steve Keirn Tom Prichard Ricky Steamboat Debut August 24 , 2006 Maryse Mizanin ( / məˈriːs / ; née Ouellet ; born January 21 , 1983 ) is a
French Canadian professional wrestler , professional wrestling manager , actress , businesswoman and glamour model currently signed to WWE under the ring name
Maryse , performing on the SmackDown brand as the manager of her real - life husband The Miz .
</item 6>

<item 7>
Maryse Ouellet
In late - 2011 , she announced plans for a clothing and jewelry line called House of Maryse , and later began working as a realtor . In November 2016 , she
began starring in the reality television series Total Divas on E ! as part of the main cast . She and her husband The Miz will also star in their own reality
show titled Miz & Mrs. that will premiere in 2018 . Contents ( hide ) 1 Early life and career 2 Professional wrestling career 2.1 World Wrestling Entertainment
/ WWE 2.1. 1 Diva Search and developmental territories ( 2006 -- 2007 ) 2.1. 2 Early feuds ( 2006 -- 2008 ) 2.1. 3 Divas Champion ( 2008 -- 2010 ) 2.1. 4
Managing Ted DiBiase and departure ( 2010 -- 2011 ) 2.2 Independent circuit ( 2012 ) 2.3 Return to WWE 2.3.
</item 7>

<item 8>
Maryse Ouellet
In 2018 , Maryse along with The Miz will star in a reality television series titled Miz & Mrs . Maryse has appeared in four WWE video games . She made her in -
game debut at WWE Smackdown vs. Raw 2010 , later appearing in WWE Smackdown vs. Raw 2011 , WWE ' 12 , and returned in WWE 2K18 . Filmography ( edit ) Film (
edit ) Year Title Role Notes Octobre Pouilleuse Film debut 2015 Sharknado 3 : Oh Hell No !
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
On June 4 , at Extreme Rules , Maryse was in Miz 's corner when he won the WWE Intercontinental Championship for the seventh time by defeating Ambrose . In
September , following her pregnancy announcement , Maryse stopped appearing on television . On January 22 , 2018 , in the Raw 25 Years special episode , Maryse
was honored as part of a segment involving women considered legends that contributed to the company 's success , including the Bella Twins , Kelly Kelly ,
Lilian Garcia , Torrie Wilson , Michelle McCool , Terri Runnels , Maria Kanellis and the Hall of Famers Jacqueline and Trish Stratus . Other media ( edit )
Maryse and Miz in July 2016 In April 2007 , she appeared alongside fellow WWE Divas Ashley , Torrie Wilson , Brooke Adams , Layla , and Kelly Kelly in Timbaland
's music video `` Throw It On Me '' featuring The Hives . Ouellet also appeared in the January 2009 issue of Muscle & Fitness , along with Eve Torres and
Michelle McCool . She and John Morrison were interviewed on Eurosport in the same year .
</item 10>
=== END ITEM id=31e0ca6850caf564 ===
