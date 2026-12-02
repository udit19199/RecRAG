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

=== ITEM id=a5ef18dc23fe4b95 ===
Gold sentences and facts:
Sentence 0: `` You 'll Never Find Another Love Like Mine '' ( written by Kenny Gamble & Leon Huff ) is a song performed by R&B singer Lou Rawls on his 1976 album All Things in Time . The song proved to be Rawls ' breakthrough hit , reaching number one on both the R&B and Easy Listening charts as well as number four on the dance chart and number two on the US Billboard Hot 100 , where it was kept from the top spot for two weeks by `` You Should Be Dancing '' by The Bee Gees and `` ( Shake , Shake , Shake ) Shake Your Booty '' by KC and the Sunshine Band , respectively . This was the first and only time that one of Rawls ' records managed to reach Billboard 's pop top ten . It was the first big hit for Philadelphia International to feature the reformulated MFSB , after many of the original members left Gamble and Huff for better opportunities . The song started Rawls ' live shows from 1977 on .
  Fact 0.0: "You'll Never Find Another Love Like Mine" was written by Kenny Gamble and Leon Huff.
  Fact 0.1: "You'll Never Find Another Love Like Mine" is a song performed by R&B singer Lou Rawls.
  Fact 0.2: "You'll Never Find Another Love Like Mine" is on Lou Rawls' 1976 album All Things in Time.
  Fact 0.3: "You'll Never Find Another Love Like Mine" proved to be Rawls' breakthrough hit.
  Fact 0.4: "You'll Never Find Another Love Like Mine" reached number one on the R&B chart.
  Fact 0.5: "You'll Never Find Another Love Like Mine" reached number one on the Easy Listening chart.
  Fact 0.6: "You'll Never Find Another Love Like Mine" reached number four on the dance chart.
  Fact 0.7: "You'll Never Find Another Love Like Mine" reached number two on the US Billboard Hot 100.
  Fact 0.8: On the Billboard Hot 100, "You'll Never Find Another Love Like Mine" was kept from the top spot for two weeks by "You Should Be Dancing" by The Bee Gees and by "(Shake, Shake, Shake) Shake Your Booty" by KC and the Sunshine Band, respectively.
  Fact 0.9: "You'll Never Find Another Love Like Mine" was the first and only time one of Rawls' records managed to reach Billboard's pop top ten.
  Fact 0.10: "You'll Never Find Another Love Like Mine" was the first big hit for Philadelphia International to feature the reformulated MFSB.
  Fact 0.11: Many of the original MFSB members left Gamble and Huff for better opportunities.
  Fact 0.12: The song started Lou Rawls' live shows from 1977 on.

Retrieved items:
<item 1>
Total Eclipse of the Heart
`` Need Your Love So Bad '' `` It 's Over '' Simply Believe `` Si demain . ( Turn Around ) '' `` Si tout s'arrête ( It 's a Heartache ) `` Darlin ' '' Wings ``
Louise '' Rocks and Honey `` This Is Gonna Hurt '' `` Believe in Me '' `` What You Need from Me '' `` Love Is the Knife '' `` Mom '' Collaborations `` A Rockin
' Good Way ( to Mess Around and Fall in Love ) '' `` Islands '' `` Vergiß Es ( Forget It ) '' `` Amour Éternel ( Eternal Flame ) '' `` Love 's Holding On ''
Other songs `` Sayonara Tokyo '' `` Here She Comes '' `` The Desert Is in Your Heart '' `` I Do n't Know How to Love Him '' Westlife Nicky Byrne Kian Egan Mark
Feehily Shane Filan Brian McFadden Albums Studio albums Westlife Coast to Coast World of Our Own Turnaround Allow Us to Be Frank Face to Face The Love Album
Back Home Where We Are Gravity Compilations Unbreakable : The Greatest Hits Volume 1 Greatest Hits Videos Video albums The Karaoke Collection Concert DVD Where
We Are Tour : Live from the O2 Concert tours Where Dreams Come True Tour World of Our Own Tour Unbreakable Tour Turnaround Tour No.
</item 1>

<item 2>
Now That I've Found You: A Collection
Paul McCartney ) -- 4 : 04 ( From the Album `` Within Reach '' by Tony Furtado ) `` I Do n't Believe You 've Met My Baby '' ( Autry Inman ) -- 3 : 10 ( From the
Album `` Slide Rule '' by Jerry Douglas ) `` In the Palm of Your Hand '' ( Ron Block ) -- 3 : 24 ( From the Album `` I Know Who Holds Tomorrow '' by Alison
Krauss & The Cox Family ) `` When You Say Nothing at All '' ( Paul Overstreet , Don Schlitz ) -- 4 : 21 ( From the Album `` Keith Whitley : A Tribute Album ''
performed by Alison Krauss & Union Station ) Personnel ( edit ) Alison Krauss : Vocal , Fiddle , Viola Ron Block : Vocal , Acoustic & Electric Guitars , Banjo
Russ Barenberg , Mike Marshall , Scott Nygaard , Tim Stafford : Guitars Jerry Douglas : Guitars , Dobro Sam Bush , Brent Truitt : Mandolin Stuart Duncan :
Fiddle , Harmonica ,
</item 2>

<item 3>
Let My Love Open the Door
Billboard Hot 100 59 U.S. Cashbox 92 Personnel ( edit ) Pete Townshend : vocals , guitars , synths John `` Rabbit '' Bundrick : `` straight '' keyboards Simon
Phillips : drums Tony Butler : bass guitar Ted Jensen - mastering engineer Covers ( edit ) A version of this song by Luminate appears on The Covers EP . It was
also covered by M. Ward ( for the 2005 Starbucks compilation album , Sweetheart 2005 : Love Songs ) Christian rock group Audio Adrenaline covered this song on
their 1999 album Underdog . Natalie Imbruglia covered the song on her album Male released in 2015 . Great Big Sea covered the song on their 2012 album XX .
Roger Daltrey covered the song in 2015 for a campaign involving Teen Cancer America and First Citizens Bank . A full version was released in February 2016 ,
with all proceeds going to Teen Cancer America . The group Rogue Wave also covered it in `` Cover me '' released in 2017 .
</item 3>

<item 4>
You'll Never Find Another Love Like Mine
Contents ( hide ) 1 Chart performance 1.1 Weekly charts 1.2 Year - end charts 2 Later uses 3 Cover versions 4 See also 5 References 6 External links Chart
performance ( edit ) Weekly charts ( edit ) Chart ( 1976 -- 77 ) Peak position Australia KMR 22 Canada RPM Top Singles UK 10 US Billboard Hot 100 US Billboard
Hot Dance Club Play US Billboard Hot Adult Contemporary Tracks US Billboard Hot Black Singles Year - end charts ( edit ) Chart ( 1976 ) Rank Canada 38 US
Billboard Hot 100 32 Chart ( 1977 ) Rank Australia 97 Later uses ( edit ) It can also be heard in the films The Hot Chick ( 2002 ) , Guess Who ( 2005 ) ,
Disturbia ( 2007 ) , Ice Age : Dawn of the Dinosaurs ( 2009 ) , Hit and Run ( 2012 ) , Veronica Mars ( 2014 ) , and on the TV sitcoms My Wife and Kids ( 2001 --
2005 ) , in which Lou Rawls himself sings it to Damon Wayans during a colonoscopy ,
</item 4>

<item 5>
You'll Never Find Another Love Like Mine
in which Lou Rawls himself sings it to Damon Wayans during a colonoscopy , That ' 70s Show ( 1998 -- 2006 ) , South Park ( 1997 -- ) , Two and a Half Men ( 2003
-- 2015 ) , and Psych ( 2006 -- 2014 ) . The song could also be heard in an episode of The Proud Family , where Lou Rawls sings and dances with Penny Proud . In
addition , it was performed by the singer in doll form in an Action League Now ! segment on KaBlam ! . The song `` If You Could Love Me '' by Edwyn Collins uses
many of the same chords , and has a similar sound . Rocco DiSpirito and Karina Smirnoff also danced the rumba to this song in week 2 of season 7 of Dancing with
the Stars .
</item 5>

<item 6>
You'll Never Find Another Love Like Mine
Record Research . p. 213 . Jump up ^ `` Billboard Hot 100 '' . 1976 - 09 - 04 . Retrieved 2015 - 06 - 07 . Jump up ^ `` Billboard Hot 100 '' . 1976 - 09 - 11 .
Retrieved 2015 - 06 - 07 . Jump up ^ `` The Hits Just Keep On Comin ' : You 'll Never Find Another Love Like Mine '' . Hitsjustkeeponcomin.blogspot.com. 2005 -
01 - 12 . Retrieved 2016 - 10 - 12 . Jump up ^ ( 1 ) Jump up ^ `` Archived copy '' . Archived from the original on June 2 , 2016 . Retrieved October 27 , 2015 .
Jump up ^ `` Image : RPM Weekly - Library and Archives Canada '' . Bac-lac.gc.ca . Retrieved 2016 - 10 - 12 . Jump up ^ Whitburn , Joel ( 2002 ) . Top Adult
Contemporary : 1961 - 2001 . Record Research .
</item 6>

<item 7>
Now That I've Found You: A Collection
John MacLeod ) -- 3 : 49 ( Previously Unreleased ) `` Oh , Atlanta '' ( Mick Ralphs ) -- 4 : 41 ( Previously Unreleased ) `` Broadway '' ( Sidney & Suzanne Cox
) -- 3 : 57 ( Previously Unreleased ) `` Every Time You Say Goodbye '' ( John Pennell ) -- 3 : 13 ( From the Album `` Every Time You Say Goodbye '' by Alison
Krauss & Union Station ) `` Tonight I 'll Be Lonely Too '' ( Sidney Cox ) -- 3 : 25 ( From the Album `` I 've Got That Old Feeling '' by Alison Krauss ) ``
Teardrops Will Kiss the Morning Dew '' ( Paul Craft ) -- 3 : 38 ( From the Album `` Two Highways '' by Alison Krauss & Union Station ) `` Sleep On '' ( Nelson
Mandrell ) -- 2 : 23 ( From the Album `` Too Late to Cry '' by Alison Krauss ) `` When God Dips His Pen of Love in My Heart '' ( Cleavant Derricks ) -- 2 : 26 (
From the Album `` Everybody 's Reaching Out for Someone '' by The Cox Family ) `` I Will '' ( John Lennon ,
</item 7>

<item 8>
For What It's Worth
If I Could Turn Back Time '' `` Just Like Jesse James '' 1990s `` Heart of Stone '' `` You Would n't Know Love '' `` Baby I 'm Yours '' `` The Shoop Shoop Song
( It 's in His Kiss ) '' `` Love and Understanding '' `` Save Up All Your Tears '' `` Love Hurts '' `` Could 've Been You '' `` When Lovers Become Strangers ''
`` Oh No Not My Baby '' `` Whenever You 're Near '' `` Many Rivers to Cross '' `` Walking in Memphis '' `` One by One '' `` Not Enough Love in the World '' ``
The Sun Ai n't Gonna Shine Anymore '' `` Paradise Is Here '' `` Believe '' `` Strong Enough '' `` All or Nothing '' `` Dov'è l'amore '' 2000s `` The Music 's No
Good Without You '' `` Song for the Lonely '' `` Alive Again '' `` A Different Kind of Love Song '' `` When the Money 's Gone '' `` Love One Another '' 2010s ``
You Have n't Seen the Last of Me '' `` Woman 's World '' `` I Hope You Find It '' `` Take It Like a Man '' `` I Walk Alone '' Guest singles
</item 8>

<item 9>
Neil Diamond
Cherry '' `` The Long Way Home '' `` The Last Thing on My Mind '' `` Be '' `` Skybird '' `` Longfellow Serenade '' `` Morningside '' `` I 've Been This Way
Before '' `` The Last Picasso '' 1976 `` If You Know What I Mean '' `` Do n't Think . Feel '' `` Beautiful Noise '' 1977 `` Stargazer '' `` Lady - Oh '' ``
Desiree '' 1978 `` God Only Knows '' `` Let Me Take You In My Arms Again '' `` I 'm Glad You 're Here With Me Tonight '' `` You Do n't Bring Me Flowers '' ``
The Dancing Bumble Bee / Bumble Boogie '' 1979 `` Forever in Blue Jeans '' `` Say Maybe '' `` The American Popular Song '' `` September Morn '' Singles 1980s
1980 `` That Kind '' `` The Good Lord Loves You '' `` Dancing in the Street '' `` Love on the Rocks '' 1981 `` Hello Again '' `` America '' `` Yesterday 's
Songs '' 1982 `` On the Way to the Sky '' `` Be Mine Tonight '' `` Rainy Day Song '' `` Heartlight '' `` I 'm Alive '' `` Turn Around '' Golden Globe Award
</item 9>

<item 10>
Freaky Friday (song)
`` Get Back Up '' `` Ai n't Thinkin ' ' Bout You '' `` Champion '' `` My Last '' `` One Night Stand '' `` Best Love Song '' `` Pot of Gold '' `` Body 2 Body ''
`` Better with the Lights Off '' `` International Love '' `` Another Round '' `` Why Stop Now '' `` Birthday Cake ( Remix ) '' `` Right by My Side '' `` Take It
to the Head '' `` I Can Only Imagine '' `` Put It Down '' `` Algo Me Gusta de Ti '' `` Celebration '' `` Ready '' `` As Your Friend '' `` For the Road '' ``
Beat It '' `` Sweet Serenade '' `` Show Me '' `` Main Chick '' `` Hold You Down '' `` Only '' `` Post to Be '' `` Waves ( Robin Schulz Remix ) '' `` Hotel '' ``
Private Show '' `` Five More Hours '' `` You Changed Me '' `` Do It Again '' `` How Many Times '' `` Fun '' `` All Eyes on You '' `` Body on Me '' `` Moses ''
`` Play No Games '' `` Player '' `` Sorry '' `` Gold Slugs '' `` Paradise '' `` Drifting '' `` Wishing '' `` Something New '' `` I 'm the Man ( Remix ) '' `` No
Romeo No
</item 10>

<item 11>
Now That I've Found You: A Collection
1995 Succeeded by Starting Over by Reba McEntire ( hide ) Alison Krauss & Union Station Alison Krauss Barry Bales Ron Block Jerry Douglas Dan Tyminski John
Pennell Jeff White Brent Truitt Mike Harman Adam Steffey Tim Stafford Studio albums Different Strokes Too Late to Cry Two Highways I 've Got That Old Feeling
Every Time You Say Goodbye I Know Who Holds Tomorrow So Long So Wrong Forget About It New Favorite Lonely Runs Both Ways Paper Airplane Windy City Compilation
albums Now That I 've Found You : A Collection Live A Hundred Miles or More : A Collection Essential Alison Krauss With Robert Plant Raising Sand Singles ``
When You Say Nothing at All '' `` Baby Now That I 've Found You '' `` Baby Mine '' `` The Lucky One '' `` Missing You '' `` Please Read the Letter '' `` Rich
Woman '' Featured singles `` Teach Your Children '' `` Somewhere in the Vicinity of the Heart '' `` It 's Not Over '' `` Buy Me a Rose '' `` Whiskey Lullaby ''
Related articles Discography Awards and nominations Alison Brown Robert Plant Viktor Krauss Up !
</item 11>

<item 12>
For What It's Worth
Tour 2011 Retrieved from `` https://en.wikipedia.org/w/index.php?title=For_What_It%27s_Worth&oldid=815118566 '' Categories : 1966 songs 1967 singles 1969
singles Atco Records singles Buffalo Springfield songs Cher songs Counterculture of the 1960s Grammy Hall of Fame Award recipients Protest songs Songs about
California Songs written by Stephen Stills Song recordings produced by Arif Mardin Song recordings produced by Tom Dowd Song recordings produced by Jerry Wexler
Hidden categories : Articles with hAudio microformats Talk Contents About Wikipedia Čeština Español Français Italiano Nederlands Norsk nynorsk Português Русский
Srpskohrvatski / српскохрватски Українська Edit links This page was last edited on 12 December 2017 , at 21 : 49 . Text is available under the Creative Commons
Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a
registered trademark of the Wikimedia Foundation , Inc.
</item 12>

<item 13>
You'll Never Find Another Love Like Mine
The song proved to be Rawls ' breakthrough hit , reaching number one on both the R&B and Easy Listening charts as well as number four on the dance chart and
number two on the US Billboard Hot 100 , where it was kept from the top spot for two weeks by `` You Should Be Dancing '' by The Bee Gees and `` ( Shake , Shake
, Shake ) Shake Your Booty '' by KC and the Sunshine Band , respectively . This was the first and only time that one of Rawls ' records managed to reach
Billboard 's pop top ten . It was the first big hit for Philadelphia International to feature the reformulated MFSB , after many of the original members left
Gamble and Huff for better opportunities . The song started Rawls ' live shows from 1977 on . The single went on to sell over a million copies and was certified
gold by the RIAA . Contents ( hide ) 1 Chart performance 1.1 Weekly charts 1.
</item 13>

<item 14>
You'll Never Find Another Love Like Mine
Top Adult Contemporary : 1961 - 2001 . Record Research . p. 200 . Jump up ^ `` Top Singles -- Volume 26 , No. 14 & 15 , January 08 1977 '' . RPM . Library and
Archives Canada . Retrieved June 13 , 2016 . Jump up ^ `` Top 100 Hits of 1976 / Top 100 Songs of 1976 '' . Musicoutfitters.com . Retrieved 2016 - 10 - 12 .
Jump up ^ Erlewine , Michael . The Man with the Sad Face -- Review at AllMusic . Retrieved April 16 , 2015 . External links ( edit ) Lyrics of this song at
MetroLyrics ( hide ) Lou Rawls Albums Stormy Monday All Things in Time Unmistakably Lou When You Hear Lou ,
</item 14>

<item 15>
You'll Never Find Another Love Like Mine
You 'll Never Find Another Love Like Mine - wikipedia You 'll Never Find Another Love Like Mine Jump to : navigation , search `` You 'll Never Find Another Love
Like Mine '' Single by Lou Rawls from the album All Things in Time B - side `` Let 's Fall in Love All Over Again '' Released May 1976 Format 7 '' Genre R&B ,
jazz , disco Length 4 : 26 ( album version ) 3 : 36 ( single edit ) Label Philadelphia International Records Songwriter ( s ) Kenny Gamble Leon Huff Producer (
s ) Kenny Gamble Leon Huff Lou Rawls singles chronology `` A Natural Man '' ( 1971 ) `` You 'll Never Find Another Love Like Mine '' ( 1976 ) `` Groovy People
'' ( 1976 ) `` A Natural Man '' ( 1971 ) `` You 'll Never Find Another Love Like Mine '' ( 1976 ) `` Groovy People '' ( 1976 ) `` You 'll Never Find Another
Love Like Mine '' ( written by Kenny Gamble & Leon Huff ) is a song performed by R&B singer Lou Rawls on his 1976 album All Things in Time .
</item 15>

<item 16>
You'll Never Find Another Love Like Mine
Cover versions ( edit ) `` You 'll Never Find Another Love Like Mine '' has been covered by singers Michael Bublé , Laura Pausini , reggae singer John Holt and
by the Dub Pistols ( who use a sample of John Holt 's version ) on their Speakers and Tweeters album . Jazz saxophonist Stanley Turrentine covered the song on
his 1976 album The Man with the Sad Face . as did Hank Crawford on Hank Crawford 's Back . This song was also featured on The Proud Family Soundtrack . See also
( edit ) List of number - one R&B singles of 1976 ( U.S. ) List of number - one adult contemporary singles of 1976 ( U.S. ) References ( edit ) Jump up ^
Whitburn , Joel ( 2004 ) . Top R&B / Hip - Hop Singles : 1942 - 2004 . Record Research . p. 483 . Jump up ^ Whitburn , Joel ( 2004 ) . Hot Dance / Disco : 1974
- 2003 . Record Research . p. 213 .
</item 16>

<item 17>
Total Eclipse of the Heart
Hero '' Hide Your Heart `` Hide Your Heart '' `` Do n't Turn Around '' `` Save Up All Your Tears '' `` To Love Somebody '' `` The Best '' Bitterblue `` Against
the Wind '' `` Bitterblue '' `` Where Were You '' Angel Heart `` Fools Lullaby '' `` I Cry Myself to Sleep at Night '' Silhouette in Red `` You Are So Beautiful
'' Free Spirit `` You 're the One '' `` Making Love Out of Nothing at All '' `` Bridge over Troubled Water '' `` Two Out of Three Ai n't Bad '' All in One Voice
`` Angel of the Morning '' `` I Put a Spell on You '' `` The Rose '' `` He 's the King '' `` Silent Night '' Heart Strings `` Human Touch '' `` Everybody Hurts
'' `` Amazed '' `` Against All Odds ( Take a Look at Me Now ) '' `` And I Am Telling You I 'm Not Going '' `` Lean on Me '' `` In My Life '' `` Learning to Fly
'' `` Right Here Waiting '' `` I Still Have n't Found What I 'm Looking For '' `` I Ca n't Make You Love Me '' `` Need Your Love So Bad '' `` It 's Over ''
Simply Believe ``
</item 17>

<item 18>
You'll Never Find Another Love Like Mine
You 've Heard It All Let Me Be Good to You Sit Down and Talk to Me Singles `` Love Is a Hurtin ' Thing '' `` Your Good Thing ( Is About to End ) '' `` Bring It
On Home to Me '' `` You 'll Never Find Another Love Like Mine '' `` Lady Love '' Retrieved from ``
https://en.wikipedia.org/w/index.php?title=You%27ll_Never_Find_Another_Love_Like_Mine&oldid=803225603 '' Categories : 1976 singles 1976 songs Billboard Adult
Contemporary number - one singles Billboard Hot R&B / Hip - Hop Songs number - one singles Lou Rawls songs Philadelphia International Records singles Songs
written by Kenny Gamble Songs written by Leon Huff Songs from animated films Hidden categories : All articles with dead external links Articles with dead
external links from July 2016 Articles with permanently dead external links Articles with hAudio microformats Talk Contents About Wikipedia Italiano Português
Edit links This page was last edited on 1 October 2017 , at 07 : 04 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional
terms may apply .
</item 18>

<item 19>
Sunday Will Never Be the Same
Retrieved November 21 , 2016 . External links ( edit ) 037302 - Sunday Will Never Be The Same - Spanky & Our Gang , Sound Recording Division Album / Single
Titles & Performing Artists Spanky and Our Gang Oz Bach Lefty Baker Malcolm Hale Kenny Hodges Elaine McFarlane Nigel Pickering John Seiter Albums Spanky and Our
Gang Like to Get to Know You Spanky & Our Gang Live Singles `` Sunday Will Never Be the Same '' `` Lazy Day '' `` Sunday Mornin ' '' `` Like to Get to Know You
'' Retrieved from `` https://en.wikipedia.org/w/index.php?title=Sunday_Will_Never_Be_the_Same&oldid=822926228 '' Categories : 1967 songs 1967 singles Songs
written by Terry Cashman Spanky and Our Gang songs The O'Kaysions songs Mercury Records singles American pop songs Hidden categories : Articles with hAudio
microformats Talk About Wikipedia Add links This page was last edited on 29 January 2018 , at 08 : 54 . Text is available under the Creative Commons Attribution
- ShareAlike License ; additional terms may apply .
</item 19>

<item 20>
You'll Never Find Another Love Like Mine
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 20>
=== END ITEM id=a5ef18dc23fe4b95 ===

=== ITEM id=0f08ef2a60e7ed61 ===
Gold sentences and facts:
Sentence 0: Doris May Lessing, CH ("née" Tayler; 22 October 1919  – 17 November 2013) was a British novelist, poet, playwright, librettist, biographer and short story writer.
  Fact 0.0: Doris May Lessing, CH, was born Doris May Tayler (née Tayler).
  Fact 0.1: Doris May Lessing was born on 22 October 1919.
  Fact 0.2: Doris May Lessing died on 17 November 2013.
  Fact 0.3: Doris May Lessing was a British novelist.
  Fact 0.4: Doris May Lessing was a British poet.
  Fact 0.5: Doris May Lessing was a British playwright.
  Fact 0.6: Doris May Lessing was a British librettist.
  Fact 0.7: Doris May Lessing was a British biographer.
  Fact 0.8: Doris May Lessing was a British short story writer.
Sentence 1: Philip Kindred Dick (December 16, 1928 – March 2, 1982) was an American writer notable for publishing works of science fiction.
  Fact 1.0: Philip Kindred Dick was born on December 16, 1928.
  Fact 1.1: Philip Kindred Dick died on March 2, 1982.
  Fact 1.2: Philip Kindred Dick was an American writer.
  Fact 1.3: Philip Kindred Dick is notable for publishing works of science fiction.

Retrieved items:
<item 1>
The Days of Perky Pat (collection)
The Days of Perky Pat is a collection of science fiction stories by American writer Philip K. Dick.

 It was first published by Gollancz in 1990 and reprints Volume IV of "The Collected Stories of Philip K. Dick".

 It had not previously been published as a stand-alone volume.

 The stories had originally appeared in the magazines "Galaxy Science Fiction", "Science Fiction Stories", "If", "Fantastic Universe", "Fantasy and Science
Fiction", "Fantastic", "Worlds of Tomorrow", "Escapade" and "Amazing Stories".
</item 1>

<item 2>
Stephen R. Donaldson
Stephen Reeder Donaldson (born May 13, 1947) is an American fantasy, science fiction and mystery novelist, most famous for "The Chronicles of Thomas Covenant",
his ten-novel fantasy series.

 His work is characterized by psychological complexity, conceptual abstractness, moral bleakness, and the use of an arcane vocabulary, and has attracted
critical praise for its "imagination, vivid characterizations, and fast pace".

 He earned his bachelor's degree from The College of Wooster and a Master's degree from Kent State University.

 He currently resides in New Mexico.
</item 2>

<item 3>
David Ignatius
David R. Ignatius (May 26, 1950), is an American journalist and novelist.

 He is an associate editor and columnist for "The Washington Post".

 He also co-hosts PostGlobal, an online discussion of international issues at Washingtonpost.com, with Fareed Zakaria.

 He has written nine novels, including "Body of Lies", which director Ridley Scott adapted into a film.

 He is a former Adjunct Lecturer at the Kennedy School of Government at Harvard University and currently Senior Fellow to the Future of Diplomacy Program.

 He has received numerous honors, including the Legion of Honor from the French Republic, the Urbino World Press Award from the Italian Republic, and a lifetime
achievement award from the International Committee for Foreign Journalism.
</item 3>

<item 4>
Doris Lessing
Doris May Lessing, CH ("née" Tayler; 22 October 1919  – 17 November 2013) was a British novelist, poet, playwright, librettist, biographer and short story
writer.

 Her novels include "The Grass Is Singing" (1950), the sequence of five novels collectively called "Children of Violence" (1952–69), "The Golden Notebook"
(1962), "The Good Terrorist" (1985), and five novels collectively known as "Canopus in Argos: Archives" (1979–1983).
</item 4>

<item 5>
Herbert Lottman
Herbert Lottman (August 16, 1927, Brooklyn - August 27, 2014, Paris) was an American author who specialized in writing biographies on French subjects.

 An influential biographer, he published 17 biographies, 15 of which were related to French culture, commerce, or politics; including works on Albert Camus,
Colette, Gustave Flaubert, Henri Philippe Pétain, Jules Verne, and the Rothschild banking family of France.

 He wrote that, just before dying, Albert Camus was pledged to marry.

 Camus's estate tried to block his book, partly because of this controversial statement.
</item 5>

<item 6>
Penelope Fitzgerald
Penelope Fitzgerald (17 December 1916 – 28 April 2000) was an English Booker Prize-winning novelist, poet, essayist and biographer.

 In 2008, "The Times" included her in a list of "the 50 greatest British writers since 1945".

 In 2012, "The Observer" named her final novel, "The Blue Flower" one of "the ten best historical novels".
</item 6>

<item 7>
The Philip K. Dick Reader
The Philip K. Dick Reader is a collection of science fiction stories by American writer Philip K. Dick.

 It was first published by Citadel Twilight in 1997.

 Many of the stories had originally appeared in the magazines "If", "Science Fiction Adventures", "Science Fiction Stories", "Orbit", "Fantasy and Science
Fiction", "Imagination", "Future", "Galaxy Science Fiction", "Beyond Fantasy Fiction", "Satellite", "Imaginative Tales", "Fantastic Universe" and "Space Science
Fiction".

 It is identical in content and order to the edition of volume 3 of the Collected Stories of Philip K. Dick produced by the same publisher apart from the
substitution of three stories in positions 21-23 of 24 and the omission of the end notes in the Collected Stories edition.

 At press time, stories 21 and 24 had already been made into successful movie adaptations and stories 22 and 23 had been optioned.
</item 7>

<item 8>
Adjustment Team
"Adjustment Team" is a science fiction short story by American writer Philip K. Dick.

 It was first published in "Orbit Science Fiction" (September–October 1954, No. 4) with illustration by Faragasso.

 It was later reprinted in "The Sands of Mars and Other Stories" (Australian) in 1958, "The Book of Philip K. Dick" in 1973, "The Turning Wheel and Other
Stories" (United Kingdom) in 1977, "The Collected Stories of Philip K. Dick" in 1987 (Underwood–Miller), 1988 (Gollancz, United Kingdom), 1990 (Citadel
Twilight, United States), "Selected Stories of Philip K. Dick" in 2002 and in "The Early Work of Philip K. Dick, Volume One: The Variable Man & Other Stories"
in 2009.
</item 8>

<item 9>
The Mold of Yancy
"The Mold of Yancy" is a science fiction short story by American writer Philip K. Dick, first published in 1955.

 It is published in volume four of "The Collected Stories of Philip K. Dick", The Days of Perky Pat.
</item 9>

<item 10>
William H. Gass
William Howard Gass (born July 30, 1924) is an American novelist, short-story writer, essayist, critic, and former philosophy professor.

 He has written three novels, three collections of short stories, a collection of novellas, and seven volumes of essays, three of which have won National Book
Critics Circle Award prizes and one of which, "A Temple of Texts" (2006), won the Truman Capote Award for Literary Criticism.

 His 1995 novel "The Tunnel" received the American Book Award.

 His 2013 novel "Middle C" won the 2015 William Dean Howells Medal.
</item 10>

<item 11>
Philip K. Dick
Philip Kindred Dick (December 16, 1928 – March 2, 1982) was an American writer notable for publishing works of science fiction.
</item 11>

<item 12>
Jenny Diski
Jenny Diski FRSL (née Simmonds; 8 July 1947 – 28 April 2016) was an English writer.

 She had a troubled childhood, but was rescued by the older novelist Doris Lessing; she lived in Lessing's house for four years.

 Diski was educated at University College London, and worked as a teacher during the 1970s and early 1980s.
</item 12>

<item 13>
Philip K. Dick Award
The Philip K. Dick Award is a science fiction award given annually at Norwescon sponsored by the Philadelphia Science Fiction Society and (since 2005) supported
by the Philip K. Dick Trust, and named after science fiction and fantasy writer Philip K. Dick.

 It has been awarded since 1983, the year after Dick's death.

 Works that have received the award are identified on their covers as "Best Original SF Paperback".

 They are awarded to the best original paperback published each year in the US.
</item 13>

<item 14>
Roger Lancelyn Green
Roger (Gilbert) Lancelyn Green (2 November 1918 – 8 October 1987) was a British biographer and children's writer.

 He was an Oxford academic who formed part of the Inklings literary discussion group along with C. S. Lewis and J. R. R. Tolkien.
</item 14>

<item 15>
The Father-Thing (collection)
The Father-Thing is a collection of science fiction stories by American writer Philip K. Dick.

 It was first published by Gollancz in 1989 and reprints Volume III of "The Collected Stories of Philip K. Dick".

 It had not previously been published as a stand-alone volume.

 Many of the stories had originally appeared in the magazines "If", "Science Fiction Adventures", "Science Fiction Stories", "Orbit", "Fantasy and Science
Fiction", "Imagination", "Future", "Galaxy Science Fiction", "Beyond Fantasy Fiction", "Satellite", "Science Fiction Quarterly" and "Imaginative Tales".
</item 15>

<item 16>
Nelson DeMille
Nelson Richard DeMille (born August 23, 1943) is an American author of action adventure and suspense novels.

 His novels include "Plum Island", "The Charm School", and "The Gold Coast".

 DeMille has also written under the pen names Jack Cannon, Kurt Ladner, Ellen Kay and Brad Matthews.
</item 16>

<item 17>
The Good Terrorist
The Good Terrorist is a 1985 political novel written by the British novelist Doris Lessing.

 It was first published in September that year by Jonathan Cape in the United Kingdom and by Alfred A. Knopf in the United States.

 The book's protagonist is the naïve drifter Alice, who squats with a group of radicals in London and is drawn into their terrorist activities.
</item 17>

<item 18>
Keri Hulme
Keri Hulme (born 9 March 1947) is a New Zealand writer.

 Her only novel, "The Bone People", won the Booker Prize in 1985.
</item 18>

<item 19>
Duncan Haldane
Frederick Duncan Michael Haldane {'1': ", '2': ", '3': ", '4': "} (born 14 September 1951), known as F. Duncan Haldane, is a British born physicist who is
Eugene Higgins Professor of Physics at the physics department of Princeton University, and a Distinguished Visiting Research Chair at Perimeter Institute for
Theoretical Physics.

 He won the 2016 Nobel Prize in Physics with David J. Thouless and John Michael Kosterlitz.
</item 19>

<item 20>
Wickliffe Draper
Wickliffe Draper (August 9, 1891 – 1972) was an American multimillionaire and philanthropist.

 He was an ardent eugenicist and lifelong advocate of strict racial segregation.

 In 1937, he founded the Pioneer Fund, a registered charitable organisation established to provide scholarships for descendants of original white American
settlers and to support research into heredity and eugenics; he later became its principal benefactor.
</item 20>
=== END ITEM id=0f08ef2a60e7ed61 ===

=== ITEM id=dc3b3e883ef4186a ===
Gold sentences and facts:
Sentence 0: Natural Born Killers Theatrical release poster Directed by Oliver Stone Produced by Jane Hamsher Don Murphy Clayton Townsend Screenplay by Richard Rutowski Oliver Stone David Veloz Story by Quentin Tarantino Starring Woody Harrelson Juliette Lewis Robert Downey , Jr . Tommy Lee Jones Tom Sizemore Cinematography Robert Richardson Edited by Hank Corwin Brian Berdan Production company Regency Enterprises Distributed by Warner Bros . Release date August 26 , 1994 ( 1994 - 08 - 26 ) Running time 119 minutes Country United States Language English Japanese Navajo Budget $34 million Box office $50.3 million
  Fact 0.0: Natural Born Killers has a theatrical release poster.
  Fact 0.1: Natural Born Killers was directed by Oliver Stone.
  Fact 0.2: Natural Born Killers was produced by Jane Hamsher.
  Fact 0.3: Natural Born Killers was produced by Don Murphy.
  Fact 0.4: Natural Born Killers was produced by Clayton Townsend.
  Fact 0.5: Natural Born Killers has a screenplay by Richard Rutowski.
  Fact 0.6: Natural Born Killers has a screenplay by Oliver Stone.
  Fact 0.7: Natural Born Killers has a screenplay by David Veloz.
  Fact 0.8: Natural Born Killers has a story by Quentin Tarantino.
  Fact 0.9: Natural Born Killers stars Woody Harrelson.
  Fact 0.10: Natural Born Killers stars Juliette Lewis.
  Fact 0.11: Natural Born Killers stars Robert Downey, Jr.
  Fact 0.12: Natural Born Killers stars Tommy Lee Jones.
  Fact 0.13: Natural Born Killers stars Tom Sizemore.
  Fact 0.14: Natural Born Killers has cinematography by Robert Richardson.
  Fact 0.15: Natural Born Killers was edited by Hank Corwin.
  Fact 0.16: Natural Born Killers was edited by Brian Berdan.
  Fact 0.17: Natural Born Killers was produced by Regency Enterprises.
  Fact 0.18: Natural Born Killers was distributed by Warner Bros.
  Fact 0.19: Natural Born Killers has a release date of August 26, 1994.
  Fact 0.20: Natural Born Killers has a running time of 119 minutes.
  Fact 0.21: Natural Born Killers is from the United States.
  Fact 0.22: Natural Born Killers has English, Japanese and Navajo languages.
  Fact 0.23: Natural Born Killers had a budget of $34 million.
  Fact 0.24: Natural Born Killers had a box office of $50.3 million.
Sentence 1: Natural Born Killers is a 1994 American satirical black comedy crime film directed by Oliver Stone and starring Woody Harrelson , Juliette Lewis , Robert Downey Jr. , Tom Sizemore , and Tommy Lee Jones . The film was released in the United States on August 26 , 1994 . The film tells the story of two victims of traumatic childhoods who became lovers and mass murderers , and are irresponsibly glorified by the mass media .
  Fact 1.0: Natural Born Killers is a 1994 American satirical black comedy crime film.
  Fact 1.1: Natural Born Killers was directed by Oliver Stone.
  Fact 1.2: Natural Born Killers stars Woody Harrelson.
  Fact 1.3: Natural Born Killers stars Juliette Lewis.
  Fact 1.4: Natural Born Killers stars Robert Downey Jr.
  Fact 1.5: Natural Born Killers stars Tom Sizemore.
  Fact 1.6: Natural Born Killers stars Tommy Lee Jones.
  Fact 1.7: Natural Born Killers was released in the United States on August 26, 1994.
  Fact 1.8: The film tells the story of two victims of traumatic childhoods.
  Fact 1.9: The two victims became lovers.
  Fact 1.10: The two victims became mass murderers.
  Fact 1.11: The two victims are irresponsibly glorified by the mass media.

Retrieved items:
<item 1>
Natural Born Killers
( 2017 ) Retrieved from `` https://en.wikipedia.org/w/index.php?title=Natural_Born_Killers&oldid=819366442 '' Categories : 1994 films 1990s crime films 1990s
drama films American films American black comedy films American crime drama films American independent films American satirical films English - language films
Film duos Films about psychopaths Films directed by Oliver Stone Films set in the 1990s Films set in Arizona Films set in Illinois Films set in Indiana Films
set in New Mexico Films shot in multiple formats Films with live action and animation Incest in film Matricide in fiction Obscenity controversies in film
Patricide in fiction Regency Enterprises films Road movies Screenplays by Oliver Stone Screenplays by Quentin Tarantino Serial killer films Venice Grand Special
Jury Prize winners Warner Bros.
</item 1>

<item 2>
*Natural Born Killers* is a notoriously violent film, ranked by *Entertainment Weekly* in 2006 as the eighth most controversial movie in history. Its opening
shows Mickey and Mallory Knox confronting a man who sexually harasses Mallory at a New Mexico diner. The film was accused of inspiring real-life “copycat”
crimes, including the Heath High School shooting and Columbine massacre. Its soundtrack, released by Interscope on August 23, 1994, features Leonard Cohen
</item 2>

<item 3>
Natural Born Killers
Natural Born Killers - Wikipedia Natural Born Killers Jump to : navigation , search Not to be confused with Natural Born Killaz . Natural Born Killers
Theatrical release poster Directed by Oliver Stone Produced by Jane Hamsher Don Murphy Clayton Townsend Screenplay by Richard Rutowski Oliver Stone David Veloz
Story by Quentin Tarantino Starring Woody Harrelson Juliette Lewis Robert Downey , Jr . Tommy Lee Jones Tom Sizemore Cinematography Robert Richardson Edited by
Hank Corwin Brian Berdan Production company Regency Enterprises Distributed by Warner Bros . Release date August 26 , 1994 ( 1994 - 08 - 26 ) Running time 119
minutes Country United States Language English Japanese Navajo Budget $34 million Box office $50.3 million Natural Born Killers is a 1994 American satirical
black comedy crime film directed by Oliver Stone and starring Woody Harrelson , Juliette Lewis , Robert Downey Jr. , Tom Sizemore , and Tommy Lee Jones . The
film was released in the United States on August 26 , 1994 .
</item 3>

<item 4>
Natural Born Killers
As Stone himself says , `` In its own way , Natural Born Killers is ultimately a very optimistic film about the future . It 's about freedom , and the ability
of every human being to get it . '' Release Box Office This section needs expansion . You can help by adding to it . ( November 2014 ) In its opening weekend ,
Natural Born Killers grossed a total of $11,166,687 in 1,510 theaters . As of January 12 , 2007 , the film had grossed a total of $50,282,766 domestically ,
compared to its $34 million budget . Critical response The film received a mixed critical response . As of December 1 , 2017 , the review aggregator Rotten
Tomatoes records an average response of 46 % , based on 37 reviews . However , Metacritic records a score of 74 out of 100 based on 20 reviews . Roger Ebert of
the Chicago Sun - Times gave the film four stars out of four and wrote , `` Seeing this movie once is not enough . The first time is for the visceral experience
, the second time is for the meaning . ''
</item 4>

<item 5>
Natural Born Killers
The Guardian . London . May 16 , 2001 . Jump up ^ 25 Most Controversial Movies Ever , Entertainment Weekly ( archived at Internet Archive ) , 2010 - 01 - 06 ,
Archived from the original on January 6 , 2010 , retrieved 2016 - 06 - 10 CS1 maint : Unfit url ( link ) Further reading Hamsher , Jane ( 1998 ) . Killer
Instinct . Broadway . Hanley , Jason . ( 2001 ) `` Natural Born Killers : Music and Image in Postmodern Film , '' in Postmodern Music / Postmodern Thought ,
Routledge . ed . Joseph Auner and Judy Lochhead , pp. 335 -- 359 . External links Wikiquote has quotations related to : Natural Born Killers Natural Born
Killers on IMDb Natural Born Killers at Box Office Mojo Natural Born Killers at Rotten Tomatoes Natural Born Killers at Metacritic `` Natural Born Killers :
Beyond Good and Evil '' , by Heidi Nelson Hochenedel , Ph. D .
</item 5>

<item 6>
Natural Born Killers
Emil Reingold Pruitt Taylor Vince as Deputy Warden Kavanaugh Joe Grifasi as Deputy Sheriff Duncan Homolka Everett Quinton as Deputy Wurlitzer Marshall Bell as
Deputy Peter Crombie as Intense cop Grand L. Bush as Prison inmate Louis Lombardi as Deputy `` Sparky '' Dale Dye as Dale Wrigley Corey Everson as Mallory Knox
in TV reconstruction O - Lan Jones as Mabel James Gammon ( uncredited ) as Redneck buddy Mark Harmon ( uncredited ) as Mickey Knox in TV reconstruction Adrien
Brody and David Pasquesi ( uncredited ) as Gale 's cameramen Arliss Howard ( uncredited ) as Owen Traft , Mickey and Mallory 's Guardian angel / The Demon
Deleted scenes Ashley Judd as Grace Mulberry Rachel Ticotin as Prosecutor Wanda Bisbing Peter and David Paul as Simon and Norman Hun Denis Leary and Bret Hart
as Prison inmates Production Natural Born Killers was based upon a screenplay written by Quentin Tarantino , in which a married couple suddenly decide to go on
a killing spree .
</item 6>

<item 7>
Natural Born Killers
The first time is for the visceral experience , the second time is for the meaning . '' On his television show , his partner Gene Siskel agreed with him ,
adding extra praise to the scene featuring Rodney Dangerfield . Other critics found the film unsuccessful in its aims . Hal Hinson of The Washington Post
claimed that `` Stone 's sensibility is white - hot and personal . As much as he 'd like us to believe that his camera is turned outward on the culture , it 's
vividly clear that he ca n't resist turning it inward on himself . This would n't be so troublesome if Stone did n't confuse the public and the private . ''
Janet Maslin of The New York Times wrote , `` for all its surface passions , Natural Born Killers never digs deep enough to touch the madness of such events ,
or even to send them up in any surprising way . Mr. Stone 's vision is impassioned , alarming , visually inventive , characteristically overpowering . But it 's
no match for the awful truth . ''
</item 7>

<item 8>
Natural Born Killers
Dre `` Born Bad '' -- Juliette Lewis `` Fall of the Rebel Angels '' ( Edit ) -- Sergio Cervetti `` Forkboy '' -- Lard `` Batonga in Batongaville '' ( Edit ) --
`` A Warm Place '' ( Edit ) -- Nine Inch Nails `` Allah , Mohammad , Char , Yaar '' -- Nusrat Fateh Ali Khan `` The Future '' ( Edit ) -- Leonard Cohen `` What
Would U Do ? '' -- Tha Dogg Pound Tracks 10 , 13 , 18 , 20 , 23 , and 25 are assembled from various recordings and dialogue from the film . See also Film in the
United States portal 1990s portal Charles Starkweather References Jump up ^ `` NATURAL BORN KILLERS ( 18 ) '' . British Board of Film Classification . December
20 , 1994 . Retrieved September 25 , 2014 . ^ Jump up to : `` Natural Born Killers ( 1994 ) '' . Box Office Mojo. 1994 - 10 - 18 . Retrieved 2016 - 01 - 06 .
</item 8>

<item 9>
A list of references related to *Natural Born Killers*, including coverage of Oliver Stone, Rodney Dangerfield’s performance, the director’s commentary, the
film’s soundtrack and an interview with Charlie Clouser, plus a Coca-Cola advertising history. Sources include the *Observer*, BBC, *Los Angeles Times*, *MTV*
and *Scene Magazine*.
</item 9>

<item 10>
Natural Born Killers
Style Natural Born Killers is shot and edited in a frenzied and psychedelic style consisting of black and white , animation , and other unusual color schemes ,
and employing a wide range of camera angles , filters , film stocks , lenses , and special effects . Much of the film is told via parodies of television shows ,
including a scene ( I Love Mallory ) presented in the style of a sitcom about a dysfunctional family . Commercials which were commonly on the air at the time of
the film 's release make brief , intermittent appearances . In his DVD director 's commentary , Stone goes into great detail about the look of the film ,
explaining scene by scene why a particular look was chosen for a particular scene . According to Hollywood.com , Natural Born Killers is a satirical crime film
, while Foster Hirsch deemed it `` the crime film as would - be social and cultural satire '' . Stone considered it his road film , specifically naming Bonnie
and Clyde as a source of inspiration .
</item 10>

<item 11>
Natural Born Killers
Jump up ^ `` Natural Born Killers '' . Hollywood.com . Retrieved August 21 , 2016 . Jump up ^ Hirsch , Foster ( 2004 ) . Detours and Lost Highways : A Map of
Neo-Noir . Hal Leonard Corporation . p. 266 . ISBN 161774784X . Jump up ^ Lavington , Stephen . Oliver Stone . London : Virgin Books , 2004 . Jump up ^ Leong ,
Ian , Mike Sell , and Kelly Thomas . `` Mad Love , Mobile Homes , and Dysfunctional Dicks . '' The Road Movie Book . Ed . Steven Cohan and Ina Rae Hark ( 1997 )
: 70 -- 89 . Jump up ^ `` Natural Born Killers '' . Box Office Mojo . Retrieved 2007 - 01 - 12 . Jump up ^ Corliss , Richard ( 1994 - 08 - 24 ) . `` Stone Crazy
'' . Time Magazine . Retrieved 2008 - 11 - 23 .
</item 11>

<item 12>
Natural Born Killers
Entertainment Weekly ranked the film as the eighth most controversial film ever . `` Copycat '' crimes Main article : Natural Born Killers copycat crimes From
almost the moment of its release , the film has been accused of encouraging and inspiring numerous murderers in North America , including the Heath High School
shooting and the Columbine High School massacre . Soundtrack Main article : Natural Born Killers ( soundtrack ) The soundtrack was released August 23 , 1994 by
Interscope Records . `` Waiting for the Miracle '' ( Edit ) -- Leonard Cohen `` Shitlist '' -- L7 `` Moon Over Greene County '' ( Edit ) -- Dan Zanes `` Rock N
Roll Nigger '' ( Flood Remix ) -- Patti Smith `` Sweet Jane '' ( Edit ) -- Cowboy Junkies `` You Belong to Me '' -- Bob Dylan `` The Trembler '' ( Edit ) --
Duane Eddy `` Burn '' -- Nine Inch Nails `` Route 666 '' -- BB Tone Brian Berdan featuring Robert Downey Jr .
</item 12>

<item 13>
Natural Born Killers
Nytimes.com ( 1996 - 04 - 14 ) . Retrieved on 2014 - 05 - 22 . Jump up ^ Natural Born Killers ( Unrated Director 's Cut ) ( Blu - ray ) : Woody Harrelson ,
Juliette Lewis , Tom Sizemore , Oliver Stone : Movies & TV . Amazon.com . Retrieved on 2014 - 05 - 22 . Jump up ^ `` ' Natural Born Killers ' Is Banned in
Ireland '' . NY Times . Retrieved 2013 - 05 - 26 . Jump up ^ `` Irish Film Institute - Natural Born Killers '' . Irish Film Institute . Retrieved 2013 - 05 - 26
. Jump up ^ ( 1 ) Archived March 19 , 2015 , at the Wayback Machine . Jump up ^ `` Natural Born Killers given video release '' . The Guardian . London . May 16
, 2001 .
</item 13>

<item 14>
Natural Born Killers
McClusky and his guards are then quickly massacred by hordes of inmates . Mickey and Mallory steal a van and kill the last guard ; Owen 's fate is unknown .
Escaping to a rural location , they give a final interview to Gale , whose ear they have seemingly removed ( implied , but as a camera track reveals ) , before
they tell him he must die also . He attempts various arguments to change their minds , finally appealing to their trademark practice of leaving one survivor ;
Mickey informs him they are leaving a witness to tell the tale , his camera . Gale accepts his fate and extends his arms as if on a cross as they shoot him dead
while his unattended camera continues to roll . The couple is shown several years later , in an RV , with Mickey driving and a pregnant Mallory watching their
two children play . Cast Main article : List of Natural Born Killers characters Woody Harrelson as Mickey Knox Juliette Lewis as Mallory Wilson Knox Robert
Downey , Jr. as Wayne Gale Tom Sizemore as Detective Jack Scagnetti Tommy Lee Jones as Warden Dwight McClusky Rodney Dangerfield as Ed Wilson Edie McClurg as
Mrs.
</item 14>

<item 15>
Natural Born Killers
Time Magazine . Retrieved 2008 - 11 - 23 . Jump up ^ Ebert , Roger ( August 26 , 1994 ) . `` Natural Born Killers '' . Chicago Sun - Times . Retrieved 2007 - 01
- 12 . Jump up ^ Hinson , Hal ( August 26 , 1994 ) . `` Natural Born Killers '' . The Washington Post . Retrieved 2007 - 01 - 12 . Jump up ^ Maslin , Janet (
August 26 , 1994 ) . `` Natural Born Killers ; Young Lovers With a Flaw That Proves Fatal '' . The New York Times . Retrieved 2007 - 01 - 12 . Jump up ^
Berardinelli , James . `` Natural Born Killers '' . ReelViews . Retrieved 2017 - 07 - 10 . Jump up ^ FILM ; With Video , ' Cut ! ' Need n't Be the Director 's
Final Word - New York Times . Nytimes.com ( 1996 - 04 - 14 ) .
</item 15>

<item 16>
Natural Born Killers
The film was released in the United States on August 26 , 1994 . The film tells the story of two victims of traumatic childhoods who became lovers and mass
murderers , and are irresponsibly glorified by the mass media . The film is based on an original screenplay by Quentin Tarantino that was heavily revised by
writer David Veloz , associate producer Richard Rutowski , and director Stone ; Tarantino received story credit . Jane Hamsher , Don Murphy , and Clayton
Townsend produced the film , with Arnon Milchan , Thom Mount , and Stone as executive producers . The film was released theatrically on August 26 , 1994 in the
United States , February 24 , 1995 and premiered on Venice Film Festival on August 29 , 1994 . The film was a box office success , grossing over $50 million
against a production budget of $34 million , and received generally mixed to positive reviews from critics , who praised the cast 's performances , the movie 's
humor , plot , and combination of action and romance , but found the film much too violent and graphic .
</item 16>

<item 17>
*Natural Born Killers* is a 1994 American satirical black-comedy crime film directed by Oliver Stone, starring Woody Harrelson and Juliette Lewis as lovers and
mass murderers shaped by traumatic childhoods and glorified by the media. Based on a story by Quentin Tarantino, whose screenplay was heavily revised, it also
features Robert Downey Jr., Tommy Lee Jones, and Tom Sizemore. The film earned over $50 million on a $34 million budget and drew mixed
</item 17>

<item 18>
Natural Born Killers
Notorious for its violent content and inspiring `` copycat '' crimes , the film was named the eighth most controversial film in history by Entertainment Weekly
in 2006 . Contents ( hide ) 1 Plot 1.1 Prologue 1.2 Part I 1.3 Part II 1.4 Part III 2 Cast 3 Production 4 Style 5 Release 5.1 Box office 5.2 Critical response 6
Controversies 6.1 Censorship 6.2 `` Copycat '' crimes 7 Soundtrack 8 See also 9 References 10 Further reading 11 External links Plot This article 's plot
summary may be too long or excessively detailed . Please help improve it by removing unnecessary details and making it more concise . ( November 2015 ) ( Learn
how and when to remove this template message ) Prologue Mickey Knox and his wife Mallory stop at a diner in the New Mexico desert . A duo of rednecks arrive and
one begins sexually harassing Mallory while she is dancing . She briefly encourages him before beating him to a pulp , screaming `` How sexy am I now , huh
flirty boy ? '' .
</item 18>

<item 19>
James Berardinelli criticized *Natural Born Killers*, arguing that although it effectively satirized America’s appetite for violence, Oliver Stone repeated its
message so insistently that the film became unbearable. Lionsgate released a director’s cut on DVD; Stone kept ownership of his preferred cut, while
distribution rights reverted to Warner Bros. in 2009. The MPAA initially said the film would receive an NC-17 rating unless Stone made cuts.
</item 19>

<item 20>
*Natural Born Killers* was based on a Quentin Tarantino screenplay about a married couple who suddenly embark on a killing spree. The listed cast includes
Pruitt Taylor Vince, Joe Grifasi, Everett Quinton, Marshall Bell, Peter Crombie, Grand L. Bush, Louis Lombardi, Dale Dye, and Corey Everson. Mark Harmon, Arliss
Howard, Adrien Brody, and David Pasquesi appear uncredited. Deleted-scene cast members include Ashley Judd,
</item 20>
=== END ITEM id=dc3b3e883ef4186a ===

=== ITEM id=193960a5ca174081 ===
Gold sentences and facts:
Sentence 0: Hotel barge Bed and breakfast Botel Boutique hotel Bunkhouse
  Fact 0.0: Hotel barge is one of the listed terms.
  Fact 0.1: Bed and breakfast is one of the listed terms.
  Fact 0.2: Botel is one of the listed terms.
  Fact 0.3: Boutique hotel is one of the listed terms.
  Fact 0.4: Bunkhouse is one of the listed terms.

Retrieved items:
<item 1>
Category:Hotel types
This list may not reflect recent changes ( learn more ) . Albergo Diffuso Apartment hotel Hotel barge Bed and breakfast Botel Boutique hotel Bunkhouse Capsule
hotel Caravanserai Casa particular Casino hotel Choultry Condo hotel Conference and resort hotels Eco hotel Extended stay hotel Flophouse Garden hotels Gasthaus
Guest house Heuhotel Holiday cottage Hostal Hostel Ice hotel Inn Love hotel Motel Patient hotel Pension ( lodging ) Pension hotel Pentahotels Pop - up hotel
Roadhouse ( facility ) Ryokan ( inn ) Serviced apartment Hotelship Stopping house Transit hotel Turbaza Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Category:Hotel_types&oldid=766350044 '' Categories : Hotels Talk Help About Wikipedia Azərbaycanca Deutsch Español
Euskara فارسی Français 한국어 Ido Magyar Polski Português Русский ไทย Türkçe اردو 中文 Edit links This page was last edited on 19 February 2017 , at 18 : 19 . About
Wikipedia
</item 1>

<item 2>
Ownership
Personal ownership - Assets and property belonging to an individual , also known as individual ownership . Common ownership - Assets and property that are held
in common by all members of society ( or non-ownership ) . Communal ownership - Property held in common by a commune ( see Communalism ) . Collective ownership
- Assets and property that belong to a collective body of people who control their use and collect the proceeds of their operation . Private ownership - A
subset of collective property whereby a collective group of owners ( such as shareholders ) own productive property that is used by employees , usually for the
purpose of generating a profit . Cooperative ownership - Property that is owned by those who operate and use it . Also referred to as social ownership . Types
of property ( edit ) Personal property ( edit ) Main article : Personal property Personal property is a type of property . In the common law systems personal
property may also be called chattels . It is distinguished from real property , or real estate . In the civil law systems personal property is often called
movable property or movables - any property that can be moved from one location or another .
</item 2>

<item 3>
Disney's Art of Animation Resort
Four Seasons Hilton Holiday Inn Shades of Green Walt Disney World Dolphin Walt Disney World Swan Wyndham Coordinates : 28 ° 21 ′ 0.98 '' N 81 ° 32 ′ 54.59 '' W
﻿ / ﻿ 28.3502722 ° N 81.5484972 ° W ﻿ / 28.3502722 ; - 81.5484972 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Disney%27s_Art_of_Animation_Resort&oldid=799926127 '' Categories : Walt Disney World Hotels in Walt Disney World
Resort Hotel buildings completed in 2012 Hidden categories : Use mdy dates from September 2017 Coordinates on Wikidata Talk About Wikipedia Français Edit links
This page was last edited on 10 September 2017 , at 17 : 08 . About Wikipedia
</item 3>

<item 4>
Dead Sea
Tourism and leisure Ein Bokek , a resort on the Israeli shore British mandate period A golf course named for Sodom and Gomorrah was built by the British at
Kalia on the northern shore . Israel The first major Israeli hotels were built in nearby Arad , and since the 1960s at the Ein Bokek resort complex . Israel has
15 hotels along the Dead Sea shore , generating total revenues of $291 million in 2012 . Most Israeli hotels and resorts on the Dead Sea are on a six -
kilometre ( 3.7 - mile ) stretch of the southern shore . Jordan Kempinski Hotel , one of the many hotels on the Jordanian shore On the Jordanian side , nine
international franchises have opened seaside resort hotels near the King Hussein Bin Talal Convention Center , along with resort apartments , on the eastern
shore of the Dead Sea . The 9 hotels have boosted the Jordanian side 's capacity to 2,800 rooms . On November 22 , 2015 , the Dead Sea panorama road was
included along with 40 archaeological locations in Jordan , to become live on Google Street View .
</item 4>

<item 5>
Disney's Art of Animation Resort
Floridian Resort & Spa Boulder Ridge Villas at Disney 's Wilderness Lodge Copper Creek Villas & Cabins at Disney 's Wilderness Lodge Epcot Resort Area Disney 's
Beach Club Resort Disney 's BoardWalk Inn Disney 's Yacht Club Resort Star Wars Hotel Disney 's Caribbean Beach Resort None Disney 's Beach Club Villas Disney
's BoardWalk Villas Disney Riviera Resort Animal Kingdom Resort Area Disney 's Animal Kingdom Lodge Disney 's Coronado Springs Resort Disney 's All - Star
Movies Resort Disney 's All - Star Music Resort Disney 's All - Star Sports Resort Disney 's Animal Kingdom Villas Disney Springs Resort Area None Disney 's
Port Orleans Resort - French Quarter Disney 's Port Orleans Resort - Riverside None Disney 's Old Key West Resort Disney 's Saratoga Springs Resort & Spa ESPN
Wide World of Sports Resort Area None None Disney 's Art of Animation Resort Disney 's Pop Century Resort None Campsites and cabins Disney 's Fort Wilderness
Resort & Campground Residental Golden Oak at Walt Disney World Resort Non-Disney Resorts B Resort & Spa Best Western Buena Vista Palace Doubletree Four Seasons
Hilton Holiday Inn Shades of Green Walt Disney World Dolphin Walt Disney World Swan Wyndham
</item 5>

<item 6>
Disney's Art of Animation Resort
Theming ( edit ) The resort is designed `` with families in mind . '' It features four of Disney 's popular character themes : Cars , Finding Nemo , The Lion
King , and The Little Mermaid . Much like the other Disney Value Resorts , giant versions of various items are built around the hotel on each of the ten wings ,
such as a 35 - foot ( 11 m ) model of King Triton . In total , there are 1,984 rooms. of which 1,120 are family suites capable of housing up to six people ,
featuring living rooms and bedrooms . The remaining 864 sport the standard value layout . The resort has a total of ten buildings , as well as three themed
pools . Finding Nemo : The Finding Nemo section of the resort is themed with the ocean setting featured in the film , with underwater plant and animal
decorations throughout the buildings . This is the first area of the resort , which opened on May 31 , 2012 . Cars : The Cars section of the resort is themed
like the Cozy Cone Motel that has featured in the film .
</item 6>

<item 7>
Ownership
Types of owners ( edit ) In person ( edit ) Individuals may own property directly . In some societies only adult men may own property ; in other societies (
such as the Haudenosaunee ) , property is matrilinear and passed on from mother to the offspring . In most societies both men and women can own property with no
restrictions and limitations at all . Structured ownership entities ( edit ) Throughout history , nations ( or governments ) and religious organizations have
owned property . These entities exist primarily for other purposes than to own or operate property ; hence , they may have no clear rules regarding the
disposition of their property . To own and operate property , structures ( often known today as legal entities ) have been created in many societies throughout
history . The differences in how they deal with members ' rights is a key factor in determining their type . Each type has advantages and disadvantages derived
from their means of recognizing or disregarding ( rewarding or not ) contributions of financial capital or personal effort . Cooperatives , corporations ,
trusts , partnerships , and condominium associations are only some of the many varied types of structured ownership ; each type has many subtypes .
</item 7>

<item 8>
Bed
Some inexpensive hostels provide bunk beds for guests . Bunk beds are used for children in private homes . A loft bed is similar to a bunk bed , except there is
no lower bunk . This leaves space underneath for storage , other furniture , a desk etc . A captain 's bed ( also known as a `` captain bed '' , `` chest bed ''
, or `` cabin bed '' ) is a platform bed with drawers and storage compartments built in underneath . A camp bed ( also `` cot '' ) is a simple , temporary ,
portable bed used by armies and by campers . Cots are also used to provide a sleeping surface for refugees and other homeless people during disasters , floods ,
or other crises . A canopy bed is similar to a four poster bed , but the posts usually extend higher and are adorned or draped with cloth , sometimes completely
enclosing the bed . A curtained bed is a luxury bed with curtains . A daybed is a couch that is used as a seat by day and as a bed by night . Usually it has pop
up trundle which is used as bed in the night . A futon is a traditional style of Japanese bed using a mattress on a wooden frame .
</item 8>

<item 9>
Disney's Art of Animation Resort
TheDailyDisney.com . Retrieved June 6 , 2010 . ^ Jump up to : `` More details on Disney 's Art of Animation Resort '' . TheDisneyBlog.com . Retrieved June 10 ,
2010 . Jump up ^ `` Disney 's Art of Animation Resort Unveiled `` Disney Parks Blog '' . Disneyparks.disney.go.com . May 12 , 2010 . Retrieved June 6 , 2010 .
Jump up ^ `` First look at new Art of Animation Resort concept art and rooms shown at Destination D: Walt Disney World '' . Inside the Magic . External links (
edit ) Official website Art of Animation Photo Gallery at HanBan Photos Walt Disney World Resorts Location Deluxe Moderate Value Deluxe Villa / Disney Vacation
Club Magic Kingdom Resort Area Disney 's Contemporary Resort Disney 's Grand Floridian Resort & Spa Disney 's Polynesian Village Resort Disney 's Wilderness
Lodge None None Bay Lake Tower at Disney 's Contemporary Resort Disney 's Polynesian Villas & Bungalows The Villas at Disney 's Grand Floridian Resort & Spa
Boulder Ridge Villas at Disney 's Wilderness Lodge Copper Creek Villas &
</item 9>

<item 10>
Category:Hotel types
Category : Hotel types - wikipedia Help Category : Hotel types Jump to : navigation , search Wikimedia Commons has media related to Hotels by type . The main
article for this category is Hotel . Pages in category `` Hotel types '' The following 40 pages are in this category , out of 40 total . This list may not
reflect recent changes ( learn more ) .
</item 10>
=== END ITEM id=193960a5ca174081 ===
