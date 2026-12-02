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

=== ITEM id=3c6b9da2fddc3106 ===
Gold sentences and facts:
Sentence 0: The music video for `` Total Eclipse of the Heart '' was directed by Russell Mulcahy and was filmed on location at the Holloway Sanatorium , a large Victorian Gothic hospital near Virginia Water , Surrey , England . The video features Bonnie Tyler clad in white , dreaming or fantasizing about her students in a boys ' boarding school . Young men are seen dancing and participating in various school activities and singing in a choir .
  Fact 0.0: The music video for 'Total Eclipse of the Heart' was directed by Russell Mulcahy.
  Fact 0.1: The music video for 'Total Eclipse of the Heart' was filmed on location at the Holloway Sanatorium.
  Fact 0.2: The Holloway Sanatorium is a large Victorian Gothic hospital.
  Fact 0.3: The Holloway Sanatorium is near Virginia Water, Surrey, England.
  Fact 0.4: The music video features Bonnie Tyler.
  Fact 0.5: In the music video, Bonnie Tyler is clad in white.
  Fact 0.6: In the music video, Bonnie Tyler is dreaming or fantasizing about her students in a boys' boarding school.
  Fact 0.7: In the music video, young men are seen dancing.
  Fact 0.8: In the music video, young men are seen participating in various school activities.
  Fact 0.9: In the music video, young men are seen singing in a choir.

Retrieved items:
<item 1>
Total Eclipse of the Heart
Jump up ^ Wilson , Jess ( 20 March 2015 ) . `` Solar Eclipse : Spotify reveals streaming of Bonnie Tyler 's Total Eclipse of the Heart is up 214 per cent '' .
Daily Mirror . Retrieved 2 April 2015 . Jump up ^ Caulfield , Keith ( 21 August 2017 ) . `` ' Total Eclipse of the Heart ' Sales Rise More Than 500 % '' .
Billboard . Retrieved 21 August 2017 . Jump up ^ Pelletiere , Nicole ( 21 August 2017 ) . `` ' Total Eclipse of the Heart ' hits no . 1 on iTunes for solar
eclipse '' . ABC News . Retrieved 22 August 2017 . Jump up ^ Bruner , Raisa ( 16 August 2017 ) . `` Bonnie Tyler Will Sing ' Total Eclipse of the Heart ' During
the Actual Eclipse '' . Time . Retrieved 17 August 2017 . Jump up ^ Balfe , John ( 12 August 2014 ) . `` 80s Power Ballad queen Bonnie Tyler announced for
Electric Picnic '' . entertainment.ie .
</item 1>

<item 2>
Solar eclipse of August 21, 2017
Jump up ^ `` Eclipse viewing party at Canada Aviation and Space Museum CTV News '' . ctvnews.com . Retrieved August 20 , 2017 . Jump up ^ `` Where to watch the
eclipse in the Toronto area Toronto Star '' . thestar.com . Retrieved August 26 , 2017 . Jump up ^ `` Bonnie Tyler Will Sing ' Total Eclipse of the Heart '
During the Actual Total Solar Eclipse '' . Space.com . Retrieved August 21 , 2017 . Jump up ^ `` Total Eclipse of the Sun '' ( PDF ) . Jump up ^ `` Local
Circumstances of the partial eclipse in Anadyr '' . Jump up ^ Littmann , Espenak , Willcox : Totality : Eclipses of the Sun . pp 253ff ^ Jump up to : Rubin ,
Molly ( August 15 , 2017 ) . `` How to watch the Great American Eclipse , no matter where you are in the world '' . Quartz . Retrieved August 18 , 2017 . Jump
up ^ Katz , A.J.
</item 2>

<item 3>
Total Eclipse of the Heart
Steinman said in an interview with Playbill : with ' Total Eclipse of the Heart ' , I was trying to come up with a love song and I remembered I actually wrote
that to be a vampire love song . Its original title was ' Vampires in Love ' because I was working on a musical of Nosferatu , the other great vampire story .
If anyone listens to the lyrics , they 're really like vampire lines . It 's all about the darkness , the power of darkness and love 's place in the dark ... He
also told People magazine that he thought Tyler sounded like John Fogerty , and wrote the song `` to be a showpiece for her voice . '' Tyler described the song
as `` a challenge ( to sing ) , '' stating that she `` ( does n't ) like songs that anybody can sing . I like songs that need a lot of energy . '' After
Steinman presented her with the song she told The Times , `` I just had shivers right up my spine ... I could n't wait to actually get in and record it . ''
</item 3>

<item 4>
Total Eclipse of the Heart
230 . Jump up ^ Scott , David ( 16 April 2011 ) . `` Total Eclipse of the Heart : Literal Video Version '' . Retrieved 26 August 2017 . Jump up ^ Benedictus ,
Leo ( 21 April 2010 ) . `` A word on our sponsors : Total eclipse of the card '' . The Guardian . Retrieved 20 August 2014 . Jump up ^ `` Westpac brings in
Bonnie Tyler to sing at couple 's fantasy wedding '' . mUmBRELLA. 21 November 2012 . Retrieved 22 August 2014 . Jump up ^ Matthewson , Samantha ( 1 August 2017
) . `` This ' Total Eclipse of the Heart ' Parody Video for the 2017 Solar Eclipse Is Just Awesome '' . Space.com . Retrieved 3 August 2017 .
</item 4>

<item 5>
Total Eclipse of the Heart
Space.com . Retrieved 3 August 2017 . External links ( edit ) Lyrics of this song at MetroLyrics Bonnie Tyler songs Discography The World Starts Tonight `` Lost
in France '' `` More Than a Lover '' Natural Force `` It 's a Heartache '' `` Living for the City '' `` Heaven '' `` ( You Make Me Feel Like ) A Natural Woman
'' `` Here Am I '' Diamond Cut `` Too Good to Last '' `` My Guns Are Loaded '' Goodbye to the Island `` I 'm Just a Woman '' `` Sometimes When We Touch '' `` A
Whiter Shade of Pale '' `` Sitting on the Edge of the Ocean '' `` I Believe in Your Sweet Love '' Faster Than the Speed of Night `` Have You Ever Seen the Rain
? '' `` Faster Than the Speed of Night '' `` Total Eclipse of the Heart '' `` Straight from the Heart '' Secret Dreams and Forbidden Fire `` If You Were a Woman
( And I Was a Man ) '' `` Loving You 's a Dirty Job but Somebody 's Gotta Do It '' `` Band of Gold '' `` Lovers Again '' `` Holding Out for a Hero '' Hide Your
Heart `` Hide Your Heart '' `` Do n't Turn Around '' `` Save Up
</item 5>

<item 6>
Total Eclipse of the Heart
Off the Post . 16 May 2012 . Retrieved 5 September 2014 . Jump up ^ `` Bonnie Tyler : ' Forget being a star - do it for the love of it ' '' . The Guardian . 10
May 2009 . Retrieved 16 March 2014 . Jump up ^ Frost , Caroline ( 7 May 2013 ) . `` Bonnie Tyler Interview : ' I Wo n't Mind If Believe In Me Gets Nil Points At
Eurovision Song Contest ' '' . The Huffington Post . Retrieved 26 August 2014 . Jump up ^ `` Jackson , Police top Grammy Awards list '' . The Michigan Daily .
29 February 1984 . Retrieved 26 August 2014 . Jump up ^ Mahtani , Melissa ( 21 August 2017 ) . `` Bonnie Tyler sings ' Total Eclipse ' live on CNN '' ( Press
release ) . CNN . Retrieved 22 August 2017 . Jump up ^ Reed , Ryan ( 16 August 2017 ) . `` Bonnie Tyler Will Sing ' Total Eclipse of the Heart ' During Solar
Eclipse '' . Rolling Stone .
</item 6>

<item 7>
Total Eclipse of the Heart
1 Weekly charts 9.1. 2 Year - end charts 9.1. 3 Sales and certifications 9.2 Westlife version 9.3 Yuridia version 9.4 Parody versions 10 See also 11 References
12 External links Background and composition ( edit ) After her contract with RCA Records ended in 1981 , Tyler found a new manager in David Aspden and after
seeing Meat Loaf perform `` Bat Out of Hell '' live on The Old Grey Whistle Test , approached Meat Loaf 's producer Jim Steinman and asked him to be her
producer . Tyler visited Steinman in his apartment in New York in April 1982 with her manager , where she was presented with two tracks : `` Have You Ever Seen
the Rain ? '' and `` Goin ' Through the Motions '' . She stated that had she not liked the songs Steinman played for her , he would have rejected Tyler 's
invitation to collaborate . She returned to his studio apartment weeks later , where Steinman and Rory Dodd performed `` Total Eclipse of the Heart '' for her .
He also hand - picked the recording band for the song .
</item 7>

<item 8>
Total Eclipse of the Heart
Strippers Verse Club Mix ) `` Total Eclipse of the Heart '' ( Sunset Strippers Dub Mix ) `` Total Eclipse of the Heart '' ( Sunset Strippers Radio Edit ) Cover
versions and impact in Mainstream Media ( edit ) In a 2013 UK survey , the song came first in a list of most popular songs to sing in the shower , above songs
by Justin Bieber , Robbie Williams , One Direction and Elton John . In 2015 the song was voted by the British public as the nation 's third favourite 1980s
number one in a poll for ITV . `` Total Eclipse of the Heart '' received substantial media attention during the solar eclipse of March 20 , 2015 . Tyler 's
version received a 214 % increase of Spotify streams throughout the day . A similar impact was experienced during the solar eclipse of August 21 , 2017 , when
Nielsen Music reported a 503 % increase in record sales . Around that time , the song hit number one on the iTunes chart .
</item 8>

<item 9>
Total Eclipse of the Heart
Video performances have also been released on Tyler 's DVDs , Bonnie on Tour ( 2006 ) and the DVD edition of Live in Germany 1993 . Credits and personnel ( edit
) Credits adapted from AllMusic ( from the album , Faster Than the Speed of Night ) : Bonnie Tyler -- lead vocals Rick Derringer -- guitar Steve Buslowe -- bass
guitar Roy Bittan -- piano Larry Fast -- synthesizers Steve Margoshes -- additional synths Max Weinberg -- drums Jimmy Maelen -- percussion Holly Sherwood --
lead backing vocals Rory Dodd -- `` Turn around '' and backing vocals Eric Troyer -- backing vocals Other versions by Bonnie Tyler ( edit ) Since the original
release in 1983 , Tyler has re-recorded the song several times for albums and subsequent single releases . Her first and most successful re-recording of the
song was released in 2003 . Tyler recorded a French / English duet version called `` Si demain ... ( Turn Around ) '' with Kareen Antonn . It peaked at number
one in France and Belgium . Tyler released another version of the song in 2004 as a duet with Peter Brocklehurst on his album For You .
</item 9>

<item 10>
Total Eclipse of the Heart
Young men are seen dancing and participating in various school activities and singing in a choir . A long - running urban legend is that the boy who appears
throughout the video and who shakes Tyler 's hand at the end is former Italian footballer Gianfranco Zola . In a 2012 interview , Zola confirmed that he did not
appear in the video . Live performances ( edit ) Since the song 's release , Tyler performs `` Total Eclipse of the Heart '' in every concert she performs . ``
I sing it much better now than I used to , '' she told The Huffington Post . `` I think my voice is probably not as husky as it was , I think it 's mellowed a
bit . '' The song was performed at the 26th Annual Grammy Awards , held at the Shrine Auditorium , Los Angeles , on 28 February 1984 . Tyler performed a brief ,
live performance of this song on a Royal Caribbean cruise during the solar eclipse of 21 August 2017 . Live recordings of Tyler performing the song have been
released on her live albums Bonnie Tyler Live ( 2006 ) and Live in Germany 1993 ( 2011 ) .
</item 10>

<item 11>
Total Eclipse of the Heart
Retrieved 19 August 2014 . ^ Jump up to : Beviglia , Jim ( 24 February 2014 ) . `` Bonnie Tyler , `` Total Eclipse Of The Heart '' `` . American Songwriter .
Retrieved 25 February 2014 . Jump up ^ Clark , Dick ( 20 September 1983 ) . `` Bonnie Tyler aims for ' total eclipse ' of charts '' . Times - News . Retrieved
25 August 2014 . Jump up ^ Adams , Cameron ( 26 October 2006 ) . `` Meat Loaf 's a Hell raiser '' . Herald Sun . Jump up ^ Champion , Edward ( 12 September 2008
) . `` The Bat Segundo Show : Bonnie Tyler '' . The Bat Segundo Show . Retrieved 8 May 2013 . Jump up ^ Freyne , Patrick ( 20 August 2014 ) . `` Bonnie Tyler :
' There 's nothing I wo n't talk about ' '' . The Irish Times . Retrieved 20 August 2014 . Jump up ^ DeGagne , Mike .
</item 11>

<item 12>
Total Eclipse of the Heart
Jump up ^ `` American single certifications -- Nicki French -- Total Eclipse of the Heart '' . Recording Industry Association of America . If necessary , click
Advanced , then click Format , then select Single , then click SEARCH Jump up ^ `` Best - Selling Records of 1995 '' . Billboard. 108 ( 3 ) : 56 . 20 January
1996 . ISSN 0006 - 2510 . Jump up ^ Mawer , Sharon . `` Westlife -- The Love Album '' . AllMusic . All Media Network . Retrieved 12 January 2014 . Jump up ^ ``
Yuridia -- Awards '' . AllMusic . All Media Network . Retrieved 29 May 2015 . Jump up ^ `` The Top 10 Viral Videos of 2009 '' . Time . Retrieved 17 August 2010
. Jump up ^ Laderman , David ; Westrup , Laurel ( 2014 ) . Sampling Media . Oxford University Press . p. 230 . Jump up ^ Scott , David ( 16 April 2011 ) .
</item 12>

<item 13>
Total Eclipse of the Heart
Total Eclipse of the Heart - wikipedia Total Eclipse of the Heart Jump to : navigation , search For the episode of `` The Vampire Diaries '' , see Total Eclipse
of the Heart ( The Vampire Diaries ) . `` Total Eclipse of the Heart '' Artwork for UK and some European releases Single by Bonnie Tyler from the album Faster
Than the Speed of Night B - side `` Take Me Back '' ( UK ) `` Straight from the Heart '' ( US ) Released Format 7 '' 12 '' CD Length 6 : 59 ( album version ) 5
: 53 ( 2013 re-recording for the album Rocks and Honey ) 5 : 32 ( music video version ) 4 : 35 ( 2011 single version ) 4 : 30 ( single version ) 3 : 49 ( 2005
re-recording for the album Wings ) Label Columbia Songwriter ( s ) Jim Steinman Producer ( s ) Jim Steinman Bonnie Tyler singles chronology `` Sayonara Tokyo ''
( 1981 ) `` Total Eclipse of the Heart '' ( 1983 ) `` Take Me Back '' ( 1983 ) `` Sayonara Tokyo '' ( 1981 ) `` Total Eclipse of the Heart
</item 13>

<item 14>
Total Eclipse of the Heart
Donald A. Guarisco , also from AllMusic , retrospectively reviewed Faster Than the Speed of Night , and noted the song as an `` epic ballad , '' describing the
whole album as `` rock at its most melodramatic . '' Jim Beviglia from American Songwriter said that Tyler 's raspy vocals helped to legitimize the `` melodrama
inherent in the lyrics , '' and described the song as a `` garment - rending , chest - beating ( and ) emotionally exhausting ballad '' that suits the throes of
a turbulent relationship . Music video ( edit ) Holloway Sanatorium steps , which feature in the video The music video for `` Total Eclipse of the Heart '' was
directed by Russell Mulcahy and was filmed on location at the Holloway Sanatorium , a large Victorian Gothic hospital near Virginia Water , Surrey , England .
The video features Bonnie Tyler clad in white , dreaming or fantasizing about her students in a boys ' boarding school . Young men are seen dancing and
participating in various school activities and singing in a choir .
</item 14>

<item 15>
Total Eclipse of the Heart
; the singer who performed for this re-dub was Scott 's friend Felisha Noble using the pseudonym Persephone Maewyn . The video is still viewable on Funny or Die
's website , where it has received over 100,000 views , qualifying it for `` Immortal '' status since April 2012 . In 2010 , Tyler appeared in an advertisement
for MasterCard , performing a short parody of the song with its noted new lyric `` Turn around , Neville . '' She performed the original song in a similar
advertisement for Westpac in 2012 . Warby Parker produced a parody video in anticipation of the solar eclipse of August 21 , 2017 . See also ( edit ) 1983 in
British music List of best - selling singles List of Billboard Hot 100 number - one singles of 1983 List of number - one singles of 1983 ( Australia ) List of
number - one singles of 1983 ( Canada ) List of number - one singles of 1983 ( Ireland ) List of number - one singles in 1983 ( New Zealand ) References ( edit
) ^ Jump up to : `` Tyler releases new Total Eclipse '' .
</item 15>

<item 16>
Total Eclipse of the Heart
He also hand - picked the recording band for the song . `` Total Eclipse of the Heart '' had to be shortened for radio play . Tyler did not believe that the
song was radio - friendly at its full length ; the song was reduced from seven minutes and two seconds to four minutes and thirty seconds . The power ballad
remains Tyler 's most successful song , peaking at No. 1 in the United States , South Africa , Australia , New Zealand , Canada and the United Kingdom . At its
peak , it sold 60,000 copies per day , and approximately 6 million copies in total . It won the Variety Club award in the UK for best single of 1983 . The song
also made number 82 of VH1 's top 100 love songs . `` Total Eclipse of the Heart '' A sample of `` Total Eclipse of the Heart '' , performed by Bonnie Tyler .
Problems playing this file ? See media help . Tyler told Record Mirror that she thought the song was about `` someone who wants to love so badly she 's lying
there in complete darkness . ''
</item 16>

<item 17>
Total Eclipse of the Heart
) `` Sayonara Tokyo '' ( 1981 ) `` Total Eclipse of the Heart '' ( 1983 ) `` Take Me Back '' ( 1983 ) Music video `` Total Eclipse Of The Heart '' on YouTube ``
Total Eclipse of the Heart '' is a song recorded by Welsh singer Bonnie Tyler . It was written and produced by Jim Steinman , and released on Tyler 's fifth
studio album , Faster Than the Speed of Night ( 1983 ) . The song was released as a single by Columbia Records on 11 February 1983 in the United Kingdom and on
31 May 1983 in the United States . The song became Tyler 's biggest career hit , topping the UK Singles Chart , and becoming the fifth - best - selling single
in 1983 in the United Kingdom . In the United States , the single spent four weeks at the top of the charts , and was Billboard 's number - six song of the year
for 1983 .
</item 17>

<item 18>
Total Eclipse of the Heart
wikipedia.org/w/index.php?title=Total_Eclipse_of_the_Heart&oldid=822305104 '' Categories : 1980s ballads 1983 singles 1983 songs 1995 singles Billboard Hot 100
number - one singles Billboard Mainstream Top 40 ( Pop Songs ) number - one singles Bonnie Tyler songs Irish Singles Chart number - one singles Music videos
directed by Russell Mulcahy Nek songs Number - one dance singles in Canada Number - one singles in Australia Number - one singles in New Zealand Number - one
singles in Norway Number - one singles in South Africa RPM Top Singles number - one singles Song recordings produced by Jim Steinman Songs written by Jim
Steinman UK Singles Chart number - one singles Westlife songs Yuridia songs Mega Records singles Columbia Records singles Sony BMG singles Hidden categories :
CS1 French - language sources ( fr ) CS1 Italian - language sources ( it ) CS1 Spanish - language sources ( es ) Pages using citations with accessdate and no
URL CS1 Dutch - language sources ( nl ) Use dmy dates from January 2014 Articles with hAudio microformats Singlechart usages for Flanders Singlechart usages for
Germany2 Singlechart usages for
</item 18>

<item 19>
Solar eclipse of August 21, 2017
The photo was taken by retired NASA astrophysicist Fred Espenak . Videos ( edit ) Play media Illustration showing umbra ( black oval ) , penumbra ( concentric
shaded ovals ) , and path of totality ( red ) . Play media Illustration featuring several visualizations of the event . Play media Short time - lapse showing
umbra as it moves across the clouds . Play media Video of the moment totality occurred in Newberry , South Carolina Gallery ( edit ) Totality ( edit ) ( Images
where the sun is completely eclipsed by the moon ) Sequence starting at 9 : 06am , totality at 10 : 19am , and ending at 10 : 21am PDT , as seen from Corvallis
, Oregon Totality and prominences as seen from Glenrock , Wyoming Totality as seen from Columbia , Missouri Totality as seen from Sweetwater , Tennessee
Totality as seen from Saint Paul , Clarendon County , South Carolina Totality as seen from Newberry , South Carolina Transition ( edit ) ( Images showing Baily
's beads or a Diamond ring ,
</item 19>

<item 20>
Total Eclipse of the Heart
The song would have been released as the album 's second single but was cancelled due to their The Love Tour conflicts , though a promo release still reached
No. 5 on the radio charts in the Philippines . Three official remixes have been made for their version as well as a remix done by Jim Steinman , which was
ultimately rejected by the record label but has surfaced on the Internet . The song was released as promotional single on 2007 . Yuridia version ( edit )
Mexican singer Yuridia covered the song in Spanish as `` Eclipse Total del Amor '' from her second studio album Habla El Corazón in 2006 . The single peaked at
number 36 on the Billboard Latin Pop Songs chart . Parody versions ( edit ) A parody of the song and music video were published in 2009 , in what the fans and
makers call a `` literal video version '' , which is a type of video that replaces the original song lyrics with humorous lyrics describing the images in the
video . Time magazine listed it as the 6th best viral video of 2009 . This was also the 6th literal video produced by professional video editor David A. Scott
Jr.
</item 20>
=== END ITEM id=3c6b9da2fddc3106 ===

=== ITEM id=005c9eafa0809794 ===
Gold sentences and facts:
Sentence 0: The 1836 article and other sources make it clear that this verse was not used soon after 1745 , and certainly before the song became accepted as the British national anthem in the 1780s and 1790s . It was included as an integral part of the song in the Oxford Book of Eighteenth Century Verse of 1926 , although erroneously referencing the `` fourth verse '' to the Gentleman 's Magazine article of 1745 .
  Fact 0.0: The 1836 article and other sources show that this verse was not used soon after 1745.
  Fact 0.1: The 1836 article and other sources show that this verse was certainly not used before the song became accepted as the British national anthem in the 1780s and 1790s.
Sentence 1: The French Marquise de Créquy wrote in her Souvenirs that the words `` Grand Dieu , sauvez le Roi ! '' were indeed composed by Jean - Baptiste Lully in gratitude for the survival by Louis XIV of an anal fistula operation . ( The surgical knife purpose - made for the occasion is on display in the Musée d'histoire de la médecine . ) Allegedly , Lully had set words by Marie de Brinon to music , and Créquy claimed that the tune was later plagiarised by Handel , and so adopted by the British as `` un de leurs air nationaux '' . ( The entire story might have been intended as a joke . ) Translated into Latin under the title Domine , Salvum Fac Regem , it became the French anthem until 1792 . After the Battle of Culloden , the Hanover dynasty supposedly adopted this melody as the British anthem .
  Fact 1.0: The verse was included as an integral part of the song in the Oxford Book of Eighteenth Century Verse of 1926.
  Fact 1.1: The Oxford Book of Eighteenth Century Verse of 1926 erroneously referenced the 'fourth verse' to the Gentleman's Magazine article of 1745.

Retrieved items:
<item 1>
God Save the Queen
National or royal anthem of Antigua and Barbuda ( royal ) Australia ( royal ) and its dependency of Norfolk Island ( national and royal ) The Bahamas ( royal )
Barbados ( royal ) Belize ( royal ) Canada ( royal ) Grenada ( royal ) Jamaica ( royal ) New Zealand ( national and royal ) and some of its dependencies ( Cook
Islands and Niue ( royal ) and Tokelau ( national and royal ) ) Saint Kitts and Nevis ( royal ) Mauritius ( royal ) 1968 - 1992 Solomon Islands ( royal ) Tuvalu
( royal ) United Kingdom ( national and royal ) , its Crown Dependencies and its overseas territories Also known as `` God Save the King '' ( when the monarch
is male ) Music Unknown composer Adopted September 1745 Audio sample `` God Save the Queen '' file help `` God Save the Queen '' ( alternatively `` God Save the
King '' , depending on the gender of the reigning monarch ) is the national or royal anthem in a number of Commonwealth realms , their territories , and the
British Crown dependencies . The author of the tune is unknown , and it may originate in plainchant ; but an attribution to the composer John Bull is sometimes
made .
</item 1>

<item 2>
God Save the Queen
In 1902 , the musician William Hayman Cummings , quoting mid-18th century correspondence between Charles Burney and Sir Joseph Banks , proposed that the words
were based on a Latin verse composed for King James II at the Chapel Royal . O Deus optime Salvum nunc facito Regem nostrum Sic laeta victoria Comes et gloria
Salvum iam facito Tu dominum . Standard version in the United Kingdom ( edit ) `` God Save the Queen '' ( standard version ) God save our gracious Queen ! Long
live our noble Queen ! God save the Queen ! Send her victorious , Happy and glorious , Long to reign over us : God save the Queen ! O Lord our God arise ,
Scatter her enemies , And make them fall : Confound their politics , Frustrate their knavish tricks , On Thee our hopes we fix : God save us all . Thy choicest
gifts in store , On her be pleased to pour ; Long may she reign : May she defend our laws , And ever give us cause , To sing with heart and voice , God save the
Queen !
</item 2>

<item 3>
God Save the Queen
Since 2003 , `` God Save the Queen '' , considered an all inclusive Anthem for Great Britain and Northern Ireland , as well as other countries within the
Commonwealth , has been dropped from the Commonwealth Games . Northern Irish athletes receive their gold medals to the tune of the `` Londonderry Air '' ,
popularly known as `` Danny Boy '' . In 2006 , English winners heard Elgar 's Pomp and Circumstance March No. 1 , usually known as `` Land of Hope and Glory ''
, but after a poll conducted by the Commonwealth Games Council for England prior to the 2010 Games , `` Jerusalem '' was adopted as England 's new Commonwealth
Games anthem . In sports in which the UK competes as one nation , most notably as Great Britain at the Olympics , `` God Save the Queen '' is used to represent
anyone or any team that comes from the United Kingdom . Lyrics in the UK ( edit ) The Town Hall , Stratford - upon - Avon , Warwickshire ( built 1767 ) ,
bearing the painted slogan , `` God Save the King '' .
</item 3>

<item 4>
God Save the Queen
3.2 Official peace version 2.1. 4 Historic alternative verses 2.2 Performance in the UK 2.3 Other British anthems 3 Use in other Commonwealth countries 3.1
Australia 3.2 Canada 3.2. 1 Lyrics in Canada 3.3 New Zealand 3.4 Rhodesia 4 Use elsewhere 5 Musical adaptations 5.1 Classical composers 5.2 Rock adaptations 5.3
In popular culture 5.4 Computer music 6 Reception 6.1 Calls for a new national anthem / anthems 7 Notes 8 External links History ( edit ) In The Oxford
Companion to Music , Percy Scholes points out the similarities to an early plainsong melody , although the rhythm is very distinctly that of a galliard , and he
gives examples of several such dance tunes that bear a striking resemblance to `` God Save the King / Queen '' . Scholes quotes a keyboard piece by John Bull (
1619 ) which has some similarities to the modern tune , depending on the placing of accidentals which at that time were unwritten in certain cases and left to
the discretion of the player ( see musica ficta ) .
</item 4>

<item 5>
God Save the Queen
: Dean and Chapter of Westminster , 2009 , retrieved 20 August 2009 , Meanwhile the choir sings the anthem Zadok the Priest , the words of which ( from the
first Book of Kings ) have been sung at every coronation since King Edgar 's in 973 . Since the coronation of George II in 1727 the setting by Handel has always
been used . Jump up ^ Wood , William ( 1919 ) . Flag and Fleet : How the British Navy Won the Freedom of the Seas . Macmillan . Jump up ^ `` The Watchword in
the Night shall be , ' God save King Henrye ! ' The other shall answer , ' Long to raign over Us ! ' Jump up ^ The Gentleman 's Magazine Vol. 15 , October 1745
, p. 552 ^ Jump up to : Scholes p. 412 Jump up ^ God Save the King , William H. Cummings , Novello and Company Ltd , London 1902 Jump up ^ Mackay , Charles (
1851 ) . The Book of English Songs : From the Sixteenth to the Nineteenth Century . p. 203 .
</item 5>

<item 6>
God Save the Queen
Vive la reine ! There is a special Canadian verse in English which was once commonly sung in addition to the two standing verses : Our loved Dominion bless With
peace and happiness From shore to shore ; And let our Empire be Loyal , united , free , True to herself and Thee For evermore . New Zealand ( edit ) `` God Save
the Queen '' was the sole official national anthem until 1977 when `` God Defend New Zealand '' was added as a second . `` God Save the Queen '' is now most
often only played when the sovereign , governor - general or other member of the Royal Family is present , or on some occasions such as Anzac Day . In New
Zealand , the second more militaristic verse is sometimes replaced with Hickson 's verse `` Nor in this land alone ... '' ( often sung as `` Not in this land
alone '' ) , otherwise known as a `` Commonwealth verse '' .
</item 6>

<item 7>
God Save the Queen
Republic . Retrieved 11 November 2017 . External links ( edit ) Wikisource has original text related to this article : God Save the Queen Wikimedia Commons has
media related to God Save the Queen . National Anthem at the Royal Family website Streaming audio , lyrics and information about God Save the Queen Department
of Canadian Heritage -- Royal anthem page God Save Great George our King : -- article discussing different versions of the lyrics Free sheet music of God Save
the Queen from Cantorion.org A Point of View : Is it time for a new British national anthem ? BBC NEWS . Published 15 January 2016 . Retrieved 17 July 2017 .
National anthems of Europe Sovereign states Albania Andorra Armenia Austria Azerbaijan Belarus Belgium Bosnia and Herzegovina Bulgaria Croatia Cyprus Czech
Republic Denmark Estonia Finland France Georgia Germany Greece Hungary Iceland Ireland Italy Kazakhstan Latvia Liechtenstein Lithuania Luxembourg Macedonia
Malta Moldova Monaco Montenegro Netherlands Norway Poland Portugal Romania Russia San Marino Serbia Slovakia Slovenia Spain Sweden Switzerland Turkey Ukraine
United Kingdom Vatican City Territories , dependencies , other areas United Kingdom Constituent countries England Northern Ireland Scotland Wales British
Overseas Territories Gibraltar Crown dependencies Guernsey Isle of Man Jersey Counties Cornwall Lincolnshire Yorkshire Russia Adygea
</item 7>

<item 8>
God Save the Queen
Radio 4 and Radio 2 also play the National Anthem at 0700 and 0800 on the actual and official birthdays of the Queen and the birthdays of senior members of the
Royal Family . The UK 's national anthem usually prefaces The Queen 's Christmas Message ( although in 2007 it appeared at the end , taken from a recording of
the 1957 television broadcast ) , and important royal announcements , such as of royal deaths , when it is played in a slower , sombre arrangement . Other
British anthems ( edit ) Frequently , when an anthem is needed for one of the constituent countries of the United Kingdom -- at an international sporting event
, for instance -- an alternative song is used : England generally uses `` God Save the Queen '' , but `` Jerusalem '' , `` Rule , Britannia ! '' and `` Land of
Hope and Glory '' have also been used . At international test cricket matches , England has , since 2004 , used `` Jerusalem '' as the anthem . At international
rugby league matches , England uses `` God Save the Queen '' and also `` Jerusalem '' . At international rugby union and football matches , England uses `` God
Save the Queen '' .
</item 8>

<item 9>
God Save the Queen
The first music proper , a performance of the National Anthem was programmed by Christopher Strachey on the Mark II Manchester Electronic Computer at same venue
, in 1951 . Later that year , short extracts of three pieces , the first being the National Anthem , were recorded there by a BBC outside broadcasting unit :
the other pieces being `` Ba Ba Black Sheep , and `` In the Mood '' . Researchers at the University of Canterbury , Christchurch restored the acetate master
disc in 2016 and the results may be heard on Soundcloud . Reception ( edit ) The philosopher and reformer Jeremy Bentham praised `` God Save the King '' in 1796
: `` the melody recommending itself by beauty to the most polished ears , and by its simplicity to the rudest ear . A song of this complexion , implanted by the
habit of half a century in the mass of popular sentiment , can not be refused a place in the inventory of the national blessings . '' Ludwig van Beethoven wrote
`` I have to show the English a little of what a blessing ' God Save the King ' is '' . Alex Marshall , the British author of Republic or Death !
</item 9>

<item 10>
God Save the Queen
Since 1953 , the anthem is sometimes preceded by a fanfare composed by Gordon Jacob for the coronation of Queen Elizabeth II . Alternative British versions (
edit ) There have been several attempts to improve the song by rewriting the words . In the nineteenth century there was some lively debate about the national
anthem and , even then , verse two was considered to be slightly offensive . Notably , the question arose over the phrase `` scatter her enemies . '' Some
thought it placed better emphasis on the respective power of Parliament and the Crown to change `` her '' to `` our '' ; others pointed out that the theology
was somewhat dubious and substituted `` thine '' instead . Sydney G.R. Coles wrote a completely new version , as did Canon F.K. Harford . In 1836 , William
Edward Hickson wrote four alternative verses . The first , third , and fourth of these verses are appended to the National Anthem in the English Hymnal ( which
only includes verses one and three of the original lyrics ) .
</item 10>

<item 11>
God Save the Queen
Songs of Praise . Oxford University Press . Jump up ^ `` Forgotten National Anthem Sung at Halesowen Service '' . Black Country Bugle. 15 March 2007 . Retrieved
20 January 2017 . Source describes it as an `` unusual and little known version of the national anthem ... taken from the order of service for the blessing of
Halesowen 's borough charter ... on Sunday , 20 September 1936 . '' Jump up ^ Clark , Richard ( 1822 ) . An Account of the National Anthem Entitled God Save the
King ! . London . pp. 8 -- 9 . Jump up ^ Richards , Jeffrey ( 2002 ) . Imperialism and Music : Britain 1876 to 1953 . Manchester University Press . p. 90 . ISBN
0 - 7190 - 4506 - 1 .
</item 11>

<item 12>
God Save the Queen
It is the national anthem of the United Kingdom and one of two national anthems used by New Zealand since 1977 , as well as for several of the UK 's territories
that have their own additional local anthem . It is also the royal anthem -- played specifically in the presence of the monarch -- of all the aforementioned
countries , as well as Australia ( since 1984 ) , Canada ( since 1980 ) , Barbados and Tuvalu . In countries not previously part of the British Empire , the
tune of `` God Save the Queen '' has provided the basis for various patriotic songs , though still generally connected with royal ceremony . In the United
States , the melody is used for the patriotic song `` My Country , ' Tis of Thee '' . The melody is also used for the national anthem of Liechtenstein , `` Oben
am jungen Rhein '' . Beyond its first verse , which is consistent , `` God Save the Queen / King '' has many historic and extant versions . Since its first
publication , different verses have been added and taken away and , even today , different publications include various selections of verses in various orders .
In general , only one verse is sung .
</item 12>

<item 13>
God Save the Queen
In April 2007 there was an early day motion , number 1319 , to the British Parliament to propose that there should be a separate England anthem : `` That this
House ... believes that all English sporting associations should adopt an appropriate song that English sportsmen and women , and the English public , would
favour when competing as England '' . An amendment ( EDM 1319A3 ) was proposed by Evan Harris that the song `` should have a bit more oomph than God Save The
Queen and should also not involve God . '' For more information see also : National anthem of England National anthem of Scotland Hen Wlad Fy Nhadau Londonderry
Air Use in other Commonwealth countries ( edit ) `` God Save the King / Queen '' was exported around the world via the expansion of the British Empire , serving
as each country 's national anthem . Throughout the Empire 's evolution into the Commonwealth of Nations , the song declined in use in most states which became
independent .
</item 13>

<item 14>
God Save the Queen
Notes ( edit ) ^ Jump up to : `` National Anthem '' . The official website of The British Monarchy . Archived from the original on 2 September 2014 . Retrieved
21 August 2014 . Jump up ^ `` Isle of Man '' . nationalanthems.info . Archived from the original on 27 September 2010 . Retrieved 17 August 2010 . Jump up ^
MacLeod , Kevin S. ( 2008 ) , A Crown of Maples ( PDF ) ( 1 ed . ) , Ottawa : Queen 's Printer for Canada , p . I , ISBN 978 - 0 - 662 - 46012 - 1 , retrieved
25 June 2010 Jump up ^ `` United Kingdom - God Save the Queen '' . NationalAnthems.me . Retrieved 23 November 2011 . Jump up ^ cf . the versions in the hymn
books English Hymnal , Hymns Ancient and Modern , and Songs of Praise Jump up ^ `` Thatcher funeral : Her Majesty Queen Elizabeth II , Prince Philip arrive '' .
YouTube .
</item 14>

<item 15>
God Save the Queen
The 1836 article and other sources make it clear that this verse was not used soon after 1745 , and certainly before the song became accepted as the British
national anthem in the 1780s and 1790s . It was included as an integral part of the song in the Oxford Book of Eighteenth Century Verse of 1926 , although
erroneously referencing the `` fourth verse '' to the Gentleman 's Magazine article of 1745 . On the opposing side , Jacobite beliefs were demonstrated in an
alternative verse used during the same period : God bless the prince , I pray , God bless the prince , I pray , Charlie I mean ; That Scotland we may see Freed
from vile Presbyt'ry , Both George and his Feckie , Ever so , Amen . In May 1800 , following an attempt to assassinate King George III at London 's Drury Lane
theatre , playwright Richard Sheridan immediately composed an additional verse , which was sung from the stage the same night : From every latent foe From the
assassins blow God save the King O'er him Thine arm extend For Britain 's sake defend Our father , king , and friend God save the King !
</item 15>

<item 16>
God Save the Queen
The phrase `` God Save the King '' is much older than the song , appearing , for instance , several times in the King James Bible . A text based on the 1st Book
of Kings Chapter 1 : verses 38 -- 40 , `` ... And all the people rejoic 'd , and said : God save the King ! Long live the King ! May the King live for ever ,
Amen '' , has been sung at every coronation since that of King Edgar in 973 . Scholes says that as early as 1545 `` God Save the King '' was a watchword of the
Royal Navy , with the response being `` Long to reign over us '' . He also notes that the prayer read in churches on anniversaries of the Gunpowder Plot
includes words which might have formed part of the basis for the second verse `` Scatter our enemies ... assuage their malice and confound their devices '' . In
1745 , The Gentleman 's Magazine published `` God save our lord the king : A new song set for two voices '' , describing it `` As sung at both Playhouses '' (
the Theatres Royal at Drury Lane and Covent Garden ) .
</item 16>

<item 17>
God Save the Queen
`` God Save the Queen '' Song by Queen from the album A Night at the Opera Released Recorded 1975 at Sarm East Studios Length 1 : 15 Label EMI , Parlophone (
Europe ) Elektra , Hollywood ( US ) Songwriter ( s ) Brian May Producer ( s ) Queen , Roy Thomas Baker A Night at the Opera track listing 12 tracks Side one ``
Death on Two Legs ( Dedicated to ... ) '' `` Lazing on a Sunday Afternoon '' `` I 'm in Love with My Car '' `` You 're My Best Friend '' `` ' 39 '' `` Sweet
Lady '' `` Seaside Rendezvous '' Side two `` The Prophet 's Song '' `` Love of My Life '' `` Good Company '' `` Bohemian Rhapsody '' `` God Save the Queen '' In
1977 , the Sex Pistols recorded a song titled `` God Save the Queen '' in open reference to the National Anthem and the Queen 's Silver Jubilee celebrations
that year , with the song intending to stand for sympathy for the working class and resentment of the monarchy . They were banned from many venues , censored by
mainstream media , and reached number 2 on the official U.K.
</item 17>

<item 18>
God Save the Queen
It became the anthem of the Austrian Empire after the end of the Holy Roman Empire with revised lyrics , its tune ultimately being used for the German national
anthem . The tune of `` God Save the King '' was adopted for the Prussian royal anthem `` Heil Dir im Siegerkranz '' . Franz Liszt wrote a piano paraphrase on
the anthem ( S. 259 in the official catalogue , c. 1841 ) . Johann Strauss I quoted `` God Save the Queen '' in full at the end of his waltz Huldigung der
Königin Victoria von Grossbritannien ( Homage to Queen Victoria of Great Britain ) Op. 103 , where he also quoted Rule , Britannia ! in full at the beginning of
the piece . Siegfried August Mahlmann in the early 19th century wrote alternate lyrics to adapt the hymn for the Kingdom of Saxony , as `` Gott segne
Sachsenland '' ( `` God Bless Saxony '' ) . Heinrich Marschner used the anthem in his `` Grande Ouverture solenne '' , op. 78 ( 1842 ) .
</item 18>

<item 19>
God Save the Queen
William Hickson 's alternative version ( edit ) William Hickson 's alternative ( 1836 ) version includes the following verses , of which the first , third , and
fourth have some currency as they are appended to the National Anthem in the English Hymnal . The fourth verse was sung after the traditional first verse at the
Queen 's Golden Jubilee National Service of Thanksgiving in 2002 and during the raising of the Union Flag during the closing ceremonies of the 2008 Summer
Olympics . God bless our native land ! May Heav'n's protecting hand Still guard our shore : May peace her power extend , Foe be transformed to friend , And
Britain 's rights depend On war no more . O Lord , our monarch bless With strength and righteousness : Long may she reign : Her heart inspire and move With
wisdom from above ; And in a nation 's love Her throne maintain May just and righteous laws Uphold the public cause , And bless our Isle : Home of the brave and
free , Thou land of Liberty , We pray that still on thee Kind Heav'n may smile .
</item 19>

<item 20>
God Save the Queen
Send him victorious Happy and glorious Long to reign over us God save the king ! Use in the United Kingdom ( edit ) See also : National anthem of England The
phrase `` God Save the King '' in use as a rallying cry to the support of the monarch and the UK 's forces `` God Save the Queen '' is the national anthem of
the United Kingdom of Great Britain and Northern Ireland . Like many aspects of British constitutional life , its official status derives from custom and use ,
not from Royal Proclamation or Act of Parliament . In general only one or two verses are sung , but on rare occasions three . The variation in the UK of the
lyrics to `` God Save the Queen '' is the oldest amongst those currently used , and forms the basis on which all other versions used throughout the Commonwealth
are formed ; though , again , the words have varied throughout these years . England has no official national anthem of its own ; `` God Save the Queen '' is
treated as the English national anthem when England is represented at sporting events ( though there are some exceptions to this rule , such as cricket where
Jerusalem is used ) .
</item 20>
=== END ITEM id=005c9eafa0809794 ===

=== ITEM id=8edc3f5eee601041 ===
Gold sentences and facts:
Sentence 0: `` Go Tell It on the Mountain '' is an African - American spiritual song , compiled by John Wesley Work , Jr. , dating back to at least 1865 , that has been sung and recorded by many gospel and secular performers . It is considered a Christmas carol because its original lyrics celebrate the Nativity of Jesus :
  Fact 0.0: 'Go Tell It on the Mountain' is an African-American spiritual song.
  Fact 0.1: 'Go Tell It on the Mountain' was compiled by John Wesley Work, Jr.
  Fact 0.2: 'Go Tell It on the Mountain' dates back to at least 1865.
  Fact 0.3: 'Go Tell It on the Mountain' has been sung and recorded by many gospel performers.
  Fact 0.4: 'Go Tell It on the Mountain' has been sung and recorded by many secular performers.
  Fact 0.5: 'Go Tell It on the Mountain' is considered a Christmas carol.
  Fact 0.6: The original lyrics of 'Go Tell It on the Mountain' celebrate the Nativity of Jesus.
  Fact 0.7: 'Go Tell It on the Mountain' is considered a Christmas carol because its original lyrics celebrate the Nativity of Jesus.

Retrieved items:
<item 1>
Go Tell It on the Mountain (song)
Log In modern society Advent Conspiracy Black Friday ( partying ) Black Friday ( shopping ) Bronner 's Christmas Wonderland Christmas club Christmas creep
Christmas Day ( Trading ) Act 2004 Christmas Lectures Christmas Mountains Christmas truce Controversies Cyber Monday Economics Giving Tuesday El Gordo Holiday
season In July In August Leon Day NBA games NFL games Puritan New England American Civil War Post-War United States Running of the Santas SantaCon Santa 's
Candy Castle Small Business Saturday Super Saturday Virginia O'Hanlon White Christmas Winter festivals WWE Tribute to the Troops Xmas Food and drink Dinner
Joulupöytä Julebord Kūčios Réveillon Twelve - dish supper Smörgåsbord Wigilia Sweets bûche de Noël Cake Candy cane Cookies Fruitcake Gingerbread Kourabiedes
Melomakarono Mince pie Pavlova Pecan pie Pumpkin pie Pudding Rosca de reyes Szaloncukor Turrón Soup Menudo Sauce Cranberry sauce Beverages Apple cider
Champurrado Eggnog Mulled wine Smoking Bishop Ponche crema Dumpling Hallaca Tamale Meat Ham Roast goose Romeritos Turkey Stuffing Portal Retrieved
</item 1>

<item 2>
Go Tell It on the Mountain (song)
Unsourced material may be challenged and removed . ( December 2016 ) ( Learn how and when to remove this template message ) In 1963 , the musical team Peter ,
Paul and Mary , along with their musical director Milt Okun , adapted and rewrote `` Go Tell It on the Mountain '' as `` Tell It on the Mountain '' , their
lyrics referring specifically to : Exodus and using the phrase `` Let my people go , '' but referring implicitly to the Civil Rights struggle of the early 1960s
. This version became a moderately successful single for them ( US # 33 pop , 1964 ) . According to Religious Studies professor and Civil Rights historian
Charles Marsh , it was African American Civil Rights leader Fannie Lou Hamer who combined this song with the spiritual `` Go Down Moses , '' taking the last
line of the chorus , `` Let my people go '' and substituting it in the chorus of `` Go Tell It on the Mountain . ''
</item 2>

<item 3>
Go Tell It on the Mountain (song)
Go Tell It on the Mountain ( song ) - wikipedia Go Tell It on the Mountain ( song ) Jump to : navigation , search Go Tell It on the Mountain by unknown Genre
Christmas , spiritual Language English Published 1909 `` Go Tell It on the Mountain '' is an African - American spiritual song , compiled by John Wesley Work ,
Jr. , dating back to at least 1865 , that has been sung and recorded by many gospel and secular performers . It is considered a Christmas carol because its
original lyrics celebrate the Nativity of Jesus : `` Go tell it on the mountain , over the hills and everywhere ; go tell it on the mountain , that Jesus Christ
is born . '' Recording artists ( edit ) This section needs additional citations for verification . Please help improve this article by adding citations to
reliable sources . Unsourced material may be challenged and removed .
</item 3>

<item 4>
Go Tell It on the Mountain (song)
Marsh does not document this claim , but notes that Hamer was highly active in civil rights work beginning in the 1950s , and that the use of the Exodus story
and the singing of spirituals played a central role in her activities . Little Big Town 's 2006 non-album single version reached No. 35 on the Hot Country Songs
chart . Other artists who have recorded the song ( chiefly on either Christmas - themed music albums or collections of spirituals or folk songs ) include : 195
? : Mahalia Jackson on the album Silent Night , Holy Night 1960 : Bobby Darin on the album The 25th Day of December 1964 : Gordon MacRae on the album Firestone
Presents Your Christmas Favorites , Volume 3 1964 : Bing Crosby and Frank Sinatra on the album 12 Songs of Christmas 1964 : Simon & Garfunkel on the album
Wednesday Morning ,
</item 4>

<item 5>
Go Tell It on the Mountain (song)
Yule Cat Yule Lads Zwarte Piet Gift - bringers Saint Nicholas Santa Claus List of Christmas gift - bringers by country Traditions Advent calendar Advent candle
Advent wreath Boar 's Head Feast Candle arches Cards Carols by Candlelight Cavalcade of Magi Crackers Decorations Events and celebrations Feast of the Seven
Fishes Flying Santa Google Santa Tracker Hampers Las Posadas Letters Lights Markets Meals and feasts Moravian star Nine Lessons and Carols NORAD Tracks Santa
Nutcrackers dolls Ornaments Parades list Piñatas Pyramids Räuchermann Seals Secret Santa Spanbaum Stamps Stockings Tree Twelve Days Wassailing Windows Yule Goat
Yule log By country Australia and New Zealand Denmark Germany Hawaii Hungary Iceland Indonesia Ireland Mexico Norway Philippines Poland Romania Russia Scotland
Serbia Sweden Ukraine Music Carols list Hit singles UK Hit singles US Music books Carols for Choirs The Oxford Book of Carols The New Oxford Book of Carols Piae
Cantiones Other media Films Poetry `` Old Santeclaus with Much Delight '' `` A Visit from St. Nicholas '' Television specials Yule Log In modern society Advent
Conspiracy Black Friday ( partying ) Black Friday ( shopping ) Bronner
</item 5>

<item 6>
Go Tell It on the Mountain (song)
Dumpling Hallaca Tamale Meat Ham Roast goose Romeritos Turkey Stuffing Portal Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Go_Tell_It_on_the_Mountain_(song)&oldid=812507828 '' Categories : Christmas carols Songs about mountains Songs about
Jesus Mahalia Jackson songs Peter , Paul and Mary songs Hidden categories : Articles needing additional references from December 2016 All articles needing
additional references Talk About Wikipedia Deutsch Italiano Svenska Tagalog Edit links This page was last edited on 28 November 2017 , at 06 : 07 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 6>

<item 7>
Go Tell It on the Mountain (song)
Christmas Christmas Eve Children 's Day Boxing Day Nochebuena Saint Nicholas Day St. Stephen 's Day Sol Invictus Yule In Christianity Biblical Magi Adoration of
the Magi Adoration of the Shepherds Advent Angel Gabriel Annunciation Annunciation to the shepherds Baptism of the Lord Bethlehem Christingle Christmastide
Epiphany Herod the Great Jesus Joseph Mary Massacre of the Innocents flight into Egypt Nativity Fast Nativity of Jesus in art in later culture Nativity scene
Saint Nicholas Star of Bethlehem Twelfth Night In folklore Badalisc La Befana Belsnickel Caganer Christkind Ded Moroz Elves Father Christmas Grýla Jack Frost
Joulupukki Knecht Ruprecht Korvatunturi Krampus Mikulás Miner 's figure Mrs. Claus Nisse / Tomte North Pole Old Man Winter Olentzero Père Fouettard Père Noël
Rudolph the Red - Nosed Reindeer Saint Lucy Santa 's reindeer Santa 's workshop Sinterklaas Tió de Nadal Vertep Yule Cat Yule Lads Zwarte Piet Gift - bringers
Saint Nicholas Santa Claus List of
</item 7>

<item 8>
Go Tell It on the Mountain (song)
3 AM 1965 : Ray Conniff Singers on the album Here We Come A-Caroling 1971 : Bob Marley and the Wailers featuring Peter Tosh on the album The Best of The Wailers
1981 : Anne Murray on the album Christmas Wishes 1990 : Dolly Parton on the album Home for Christmas 1993 : Bruce Cockburn on the album Christmas 1996 : Vanessa
L. Williams on the album Star Bright 1998 : Cece Winans on the album His Gift 1999 : Garth Brooks on the album Garth Brooks and the Magic of Christmas 1999 :
Jewel on the album Joy : A Holiday Collection 2001 : Candi Staton on the album Christmas in My Heart 2001 : Fred Hammond on the album Christmas ... Just
Remember 2001 : Sara Evans on the album Country Christmas 2001 2002 : Jim Nabors on the album Jim Nabors Christmas 2003 : Oh Susanna on the album Maybe This
Christmas Too ?
</item 8>

<item 9>
Go Tell It on the Mountain (song)
Charles ( 1997 ) . God 's Long Summer . Princeton . p. 47 . ISBN 9780691130675 . Jump up ^ Whitburn , Joel ( 2008 ) . Hot Country Songs 1944 to 2008 . Record
Research , Inc. p. 241 . ISBN 0 - 89820 - 177 - 2 . Jump up ^ `` Firestone Your Favorite Christmas Music - Volume Three - 1964 '' . DLF Music Transfer. 2006 .
Christmas Christmas Eve Children 's Day Boxing Day Nochebuena Saint Nicholas Day St.
</item 9>

<item 10>
Go Tell It on the Mountain (song)
on the album ( various artists ) 2003 : The Blind Boys of Alabama on the album Go Tell It on the Mountain 2004 : James Taylor on the album A Christmas Album
2007 : Toby Keith on the album A Classic Christmas 2008 : Needtobreathe on the album An Alternative Christmas ( various artists ) 2008 : Sheryl Crow on the
album Home for Christmas 2009 : Big Daddy Weave on the album Christ Is Come 2012 : Pentatonix on the album PTXmas 2013 : David Crowder Band on the album Wow
Christmas : 30 Top Christian Artists and Holiday Songs 2015 : Hunter Hayes on the album Country Faith Christmas ( various artists ) 2016 : Jennifer Nettles on
the album To Celebrate Christmas 2016 : Sarah McLachlan on the album Wonderland 2016 : Blues Traveler on Go Tell It On The Mountain ( single ) 2017 : Hanson (
band ) - mashup of ' Joy To The World ' and ' Go Tell It On The Mountain ' ( ' Joy To The Mountain ' ) on the album Finally It 's Christmas References ( edit )
Jump up ^ Marsh ,
</item 10>
=== END ITEM id=8edc3f5eee601041 ===

=== ITEM id=e9676fa08e5507dd ===
Gold sentences and facts:
Sentence 0:  He is best known for his roles in "How To Be Indie" (2009–2011), "Wingin' It" (2010–2013), "" (2012–2013), and "Open Heart" (2015).
  Fact 0.0: The person described is best known for a role in 'How To Be Indie' (2009–2011).
  Fact 0.1: The person described is best known for a role in 'Wingin' It' (2010–2013).
  Fact 0.2: The person described is best known for a role in an untitled work (2012–2013).
  Fact 0.3: The person described is best known for a role in 'Open Heart' (2015).
Sentence 1: Open Heart is a 2015 American-Canadian mystery-drama television series produced by the Epitome Pictures unit of DHX Media in association with marblemedia.
  Fact 1.0: Open Heart is a 2015 television series.
  Fact 1.1: Open Heart is an American-Canadian television series.
  Fact 1.2: Open Heart is a mystery-drama television series.
  Fact 1.3: Open Heart was produced by the Epitome Pictures unit of DHX Media.
  Fact 1.4: Open Heart was produced in association with marblemedia.

Retrieved items:
<item 1>
Wingin' It
Wingin' It (originally titled Angel on Campus prior to its debut) is a Canadian teen sitcom which aired on Family.

 The series was produced by Temple Street Productions in association with Family.

 It stars Demetrius Joyette and Dylan Everett.

 This show included guest-stars from other Family Channel shows such as "The Latest Buzz".

 It was announced that the series was renewed for a third season on June 13, 2011.

 Family announced that the series is not planned for a fourth season.
</item 1>

<item 2>
Dan Flannery
Arthur Daniel Flannery (born March 10, 1944) is an American actor from Evanston, Illinois.

 He has played roles in several movies, short films, and T.V. shows from a variety of genres including drama, action, and thriller.

 His filmography includes The Straight Story (1999), and Contagion (2011) and T.V. series such as Empire (2015 TV series) and Boss (2011-2012).
</item 2>

<item 3>
Pilot (Studio 60 on the Sunset Strip)
"Pilot" is the first episode of the television series "Studio 60 on the Sunset Strip".

 The episode was first aired in the United States on the NBC network on September 18, 2006.

 Written by series creator Aaron Sorkin, and directed by executive producer Thomas Schlamme, the episode introduces the chaotic behind-the-scenes depiction of a
fictional "Saturday Night Live" type show also called "Studio 60 on the Sunset Strip".
</item 3>

<item 4>
The Runaways (film)
The Runaways is a 2010 American drama film about the 1970s rock band of the same name written and directed by Floria Sigismondi.

 It is based on the book "Neon Angel: A Memoir of a Runaway" by the band's original lead vocalist Cherie Currie.

 The film stars Dakota Fanning as Currie, Kristen Stewart as rhythm guitarist and vocalist Joan Jett, and Michael Shannon as record producer Kim Fowley.

 "The Runaways" depicts the formation of the band in 1975 and focuses on the relationship between Currie and Jett until Currie's departure from the band.

 The film grossed about $4.7 million worldwide and received generally favorable reviews from critics.
</item 4>

<item 5>
Frenemies (film)
Frenemies is a 2012 teen comedy-drama television film and anthology based on the novel of the same name by Alexa Young which premiered on Disney Channel.

 It features an ensemble cast starring Bella Thorne, Zendaya, Stefanie Scott, Nick Robinson, Mary Mouser and features Connor Price, Jascha Washington and Dylan
Everett.

 The film follows three pairs of teenage friends that go from friends to enemies and back again.

 The film was directed by Daisy Mayer and written by Dava Savel, Wendy Weiner, and Jim Krieg.

 The Disney Channel Original Movie premiered on January 13, 2012 in the United States and Canada.
</item 5>

<item 6>
Rachelle Lefevre
Rachelle Lefevre ( ; born February 1, 1979) is a Canadian actress.

 She has starred in the television series "Big Wolf on Campus" and had recurring roles in "What About Brian", "Boston Legal", and "Swingtown".

 She played the vampire Victoria Sutherland in the first two films of the "Twilight" saga, before being replaced by Bryce Dallas Howard in the third
installment, "", due to scheduling conflicts with her role in the film "Barney's Version".

 In 2011, she starred in the ABC medical drama "Off the Map", followed by the CBS series "A Gifted Man" (2011–2012) and "Under the Dome" (2013–2015).
</item 6>

<item 7>
Zooey Deschanel filmography
American actress Zooey Deschanel made her film debut in the 1999 comedy feature "Mumford".

 She went on to gained public attention by co-starred in the comedy-drama "Almost Famous" (2000), the independent drama "Manic" (2001), opposite Joseph
Gordon-Levitt, and the comedy-drama "The Good Girl" (2002).

 She landed her first major role as a 18-year-old virgin in the romantic drama "All the Real Girls" (2003), for which she was nominated for an Independent
Spirit Award for Best Female Lead.

 Deschanel's biggest commercial success, as of 2017, came with the Christmas-fantasy film "Elf" (also in 2003), which grossed over $220 million worldwide.
</item 7>

<item 8>
Dean Winchester
Dean Winchester is a fictional character and one of the two protagonists of the American drama television series "Supernatural".

 He is portrayed by Jensen Ackles.

 Other versions of the character having been portrayed by Hunter Brochu (toddler), Ridge Canipe (child), Nicolai Lawton-Giustra (pre-teen), Brock Kelly and
Dylan Everett (teen), and Chad Everett (elderly).
</item 8>

<item 9>
Dylan Everett
Dylan Everett (born January 24, 1995) is a Canadian actor.

 He is best known for his roles in "How To Be Indie" (2009–2011), "Wingin' It" (2010–2013), "" (2012–2013), and "Open Heart" (2015).
</item 9>

<item 10>
Everest (2015 film)
Everest is a 2015 British-American biographical adventure film directed and co-produced by Baltasar Kormákur, co-produced by Tim Bevan, Eric Fellner, Nicky
Kentish Barnes, Tyler Thompson and Brian Oliver and written by William Nicholson and Simon Beaufoy, adapted from Beck Weathers' memoir "Left for Dead: My
Journey Home from Everest" (2000).

 It stars an ensemble cast of Jason Clarke, Josh Brolin, John Hawkes, Robin Wright, Michael Kelly, Sam Worthington, Keira Knightley, Emily Watson, and Jake
Gyllenhaal.

 It is based on the real events of the 1996 Mount Everest disaster, and focuses on the survival attempts of two expedition groups, one led by Rob Hall (Clarke)
and the other by Scott Fischer (Gyllenhaal).
</item 10>

<item 11>
Terry Ray (actor)
He wrote and starred in two more shows at the Dorothy Chandler Pavilion, one co-starring Amanda Bynes and the other Hilary Duff.

<br><br>Terry is also the voice of the "Gaydar Gun", a spinoff toy from the film Gaydar.
</item 11>

<item 12>
Josh Charles
Joshua Aaron "Josh" Charles (born September 15, 1971) is an American stage, film and television actor.

 He is best known for the roles of Dan Rydell on "Sports Night;" Will Gardner on "The Good Wife", which earned him two Primetime Emmy Award nominations; and his
early work as Knox Overstreet in "Dead Poets Society".
</item 12>

<item 13>
Terry Ray (actor)
Terry Ray (born February 12, 1961) is an American actor, screenwriter, and producer.

 Some of his work includes "Gaydar" and "Cost of Living" (2009).

 Ray is the creator and writer of "here!

 TV"'s sitcom "From Here on OUT", the first original gay sitcom created by a gay network.

 Terry stars in the sitcom, along with Juliet Mills, Suzanne Whang and T.J. Hoban.

<br><br>Terry Ray's 1987 appearance on Scrabble (game show) is noted as number 3 in the "10 Great Gay Moments in Game Show History", after Charles Nelson Reilly
and Paul Lynde.

 In the same appearance, Terry was also named as one of the "5 Weirdest Game Show Contestants Ever", by Movieline.

<br><br>Terry’s first professional writing job was the stage performance “Hollywood Goes Classical" at the venerable Dorothy Chandler Pavilion starring Mickey
Rooney, Michael York, Dean Jones, Rhonda Fleming and several other classic film stars.
</item 13>

<item 14>
Don't Stop Believing (TV series)
Don't Stop Believing is a British television talent show that aired on Channel 5 in summer 2010.

 It was inspired by the musical comedy-drama "Glee", which airs in the United States on the Fox network.

 The series featured live shows in which musical performance groups competed against each other, with viewers voting on the winner.

 Solo singers were also sought to join a group to represent the United Kingdom on the American glee club circuit.

 The show was hosted by Emma Bunton, and judged by Anastacia, Duncan James, Tamzin Outhwaite and Charles "Chucky" Klapow.

 The programme was shown in simulcast on Irish TV channel 3e and repeated a week later on parent channel TV3 Ireland.

 The show was not renewed for a second series due to low ratings.
</item 14>

<item 15>
Allison Miller
Allison Miller (born September 2, 1985) is an American actress.

 She is best known for playing Michelle Benjamin on the NBC series "Kings", Skye Tate on the Fox series "Terra Nova", and Carrie on the NBC series "Go On".

 She starred as Laura Larson on the Syfy television series "Incorporated".
</item 15>

<item 16>
Single Princesses and Blind Dates
Single Princesses and Blind Dates () is a 2010 Mainland China romance and comedy serial drama starring Taiwanese actor singer Jimmy Lin as the male lead,
Chinese actress Zhao Liang as the female lead with Taiwanese actor, singer, model Dylan Kuo as the second male lead.

 It is adapted from a popular novel of the same name.

 Filming began on April 1, 2010 in Shanghai, China and ended in June 2010.

 The series began broadcasting on Chinese channel Hunan TV from September 17, 2010 on Sunday and Saturday's at 10:30 to 11:30 with 2 episodes airing per day,
ending on October 2, 2010 with 30 episodes total.

 The series with English subtitles can also be seen on web channel Hulu.

com .
</item 16>

<item 17>
Garcia Plays Dylan
Garcia Plays Dylan is an album composed of various live performances featuring Jerry Garcia playing covers of Bob Dylan songs.

 It is culled from performances from 1973–1995, and features Garcia playing with Grateful Dead, Legion of Mary, Jerry Garcia Band, and Garcia-Saunders.

 Garcia takes lead vocals on all tracks.
</item 17>

<item 18>
Kate Berlant
Kate Berlant (born July 16, 1987) is an American stand-up comedian, actress, and writer.

 She is known for appearing on "The Meltdown with Jonah and Kumail" and starring in an episode of the Netflix original series "".

 With John Early, Berlant created the Vimeo original series "555" produced by Abso Lutely Productions.

 Her father is the artist Tony Berlant.
</item 18>

<item 19>
Kathryn Drysdale
Kathryn Drysdale (born December 1981) is an English actress known for her role as Grace Shelley in The West End show "The Ruling Class" opposite James Mcavoy,
as Taylor in the movie "St Trinian's", Rhoda Swartz in Mira Nair's Vanity Fair, and Louise Brooks in the BBC comedy series "Two Pints of Lager and a Packet of
Crisps" from 2001 until her departure from the show in 2009.

 She has also starred in the fourth series of the ITV sitcom "Benidorm" and as Brownwell in William Boyd's award-winning "Any Human Heart" opposite Jim
Broadbent.

 She previously worked with Broadbent on Mira Nair's feature adaptation of William Thackery's "Vanity Fair" starring Reese Witherspoon.

 She played the role of mixed-race heiress Rhoda Swartz.

 She is also known for her role as Lizzie in the drama series "Tripping Over" by Mike Bullen.

 She appeared in "Doctor Who" as Bliss in the episode "Love & Monsters".

 She currently plays Meghan Markle in season 2 of "The Windsors".
</item 19>

<item 20>
Open Heart (TV series)
Open Heart is a 2015 American-Canadian mystery-drama television series produced by the Epitome Pictures unit of DHX Media in association with marblemedia.

 It first aired on January 20, 2015, on TeenNick in the United States and previously on YTV; now currently on ABC Spark in Canada.
</item 20>
=== END ITEM id=e9676fa08e5507dd ===
