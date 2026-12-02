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

=== ITEM id=6c7e01b28c75f3b2 ===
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
In some countries it remains as one of the official national anthems , such as in New Zealand , or as an official royal anthem , as is the case in Australia ,
Canada , Jamaica , and Tuvalu , to be played during formal ceremonies involving national royalty or vice-royalty . Australia ( edit ) Further information :
Australian royal symbols § Verbal and musical symbols In Australia , the song has standing through a Royal Proclamation issued by Governor - General Sir Ninian
Stephen on 19 April 1984 . It declared `` God Save the Queen '' to be the Royal Anthem and that it is to be played when the Australian monarch or a member of
the Royal Family is present , though not exclusively in such circumstances . The same proclamation made `` Advance Australia Fair '' the national anthem and the
basis for the `` Vice-Regal Salute '' ( the first four and last two bars of the anthem ) . Prior to 1984 , `` God Save the Queen '' was the national anthem of
Australia . Canada ( edit ) Further information : Canadian royal symbols § Verbal and musical symbols , and Anthems and nationalistic songs of Canada By
convention , `` God Save the Queen '' is the Royal Anthem of Canada .
</item 1>

<item 2>
God Save the Queen
: Dean and Chapter of Westminster , 2009 , retrieved 20 August 2009 , Meanwhile the choir sings the anthem Zadok the Priest , the words of which ( from the
first Book of Kings ) have been sung at every coronation since King Edgar 's in 973 . Since the coronation of George II in 1727 the setting by Handel has always
been used . Jump up ^ Wood , William ( 1919 ) . Flag and Fleet : How the British Navy Won the Freedom of the Seas . Macmillan . Jump up ^ `` The Watchword in
the Night shall be , ' God save King Henrye ! ' The other shall answer , ' Long to raign over Us ! ' Jump up ^ The Gentleman 's Magazine Vol. 15 , October 1745
, p. 552 ^ Jump up to : Scholes p. 412 Jump up ^ God Save the King , William H. Cummings , Novello and Company Ltd , London 1902 Jump up ^ Mackay , Charles (
1851 ) . The Book of English Songs : From the Sixteenth to the Nineteenth Century . p. 203 .
</item 2>

<item 3>
God Save the Queen
3.2 Official peace version 2.1. 4 Historic alternative verses 2.2 Performance in the UK 2.3 Other British anthems 3 Use in other Commonwealth countries 3.1
Australia 3.2 Canada 3.2. 1 Lyrics in Canada 3.3 New Zealand 3.4 Rhodesia 4 Use elsewhere 5 Musical adaptations 5.1 Classical composers 5.2 Rock adaptations 5.3
In popular culture 5.4 Computer music 6 Reception 6.1 Calls for a new national anthem / anthems 7 Notes 8 External links History ( edit ) In The Oxford
Companion to Music , Percy Scholes points out the similarities to an early plainsong melody , although the rhythm is very distinctly that of a galliard , and he
gives examples of several such dance tunes that bear a striking resemblance to `` God Save the King / Queen '' . Scholes quotes a keyboard piece by John Bull (
1619 ) which has some similarities to the modern tune , depending on the placing of accidentals which at that time were unwritten in certain cases and left to
the discretion of the player ( see musica ficta ) .
</item 3>

<item 4>
God Save the Queen
Standard version of the music ( edit ) Play media `` God Save the Queen '' sung by the public at St Giles ' Fair , Oxford , 2007 The standard version of the
melody and its key of G major are still those of the originally published version , although the start of the anthem is often signalled by an introductory
timpani roll of two bars length . The bass line of the standard version differs little from the second voice part shown in the original , and there is a
standard version in four - part harmony for choirs . The first three lines ( six bars of music ) are soft , ending with a short crescendo into `` Send her
victorious '' , and then is another crescendo at `` over us : '' into the final words `` God save the Queen '' . In the early part of the 20th century there
existed a Military Band version , usually played in march time , in the higher key of B ♭ , because it was easier for brass instruments to play in that key ,
though it had the disadvantage of being more difficult to sing : however now most Bands play it in the correct key of G .
</item 4>

<item 5>
God Save the Queen
Alex Marshall , the British author of Republic or Death ! : Travels in Search of National Anthems , called the anthem `` ludicrous '' . Calls for a New national
anthem / anthems ( edit ) There have been calls within the UK for a new national anthem , whether it be for the United Kingdom itself , Britain and / or England
( which all currently use God Save the Queen ) . There are many reasons people cite for wishing for a new national anthem , such as : from a non-religious
standpoint ( most people in the UK appear to no longer be religious ) , claims of God Save the Queen being long outdated and irrelevant in the 21st century ,
rejection of odes to promoting war and rejection of praising the monarchy from a republican perspective . A further reason is that England has no anthem of its
own for sporting contests and the like , whereas Scotland , Northern Ireland , and Wales do ; Flower of Scotland , Londonderry Air , and Land of My Fathers fill
this niche ( the former two on an unofficial basis ) , while England tends to use God Save the Queen exclusively and also unofficially . Notes ( edit ) ^ Jump
up to : `` National Anthem '' .
</item 5>

<item 6>
God Save the Queen
The 1836 article and other sources make it clear that this verse was not used soon after 1745 , and certainly before the song became accepted as the British
national anthem in the 1780s and 1790s . It was included as an integral part of the song in the Oxford Book of Eighteenth Century Verse of 1926 , although
erroneously referencing the `` fourth verse '' to the Gentleman 's Magazine article of 1745 . On the opposing side , Jacobite beliefs were demonstrated in an
alternative verse used during the same period : God bless the prince , I pray , God bless the prince , I pray , Charlie I mean ; That Scotland we may see Freed
from vile Presbyt'ry , Both George and his Feckie , Ever so , Amen . In May 1800 , following an attempt to assassinate King George III at London 's Drury Lane
theatre , playwright Richard Sheridan immediately composed an additional verse , which was sung from the stage the same night : From every latent foe From the
assassins blow God save the King O'er him Thine arm extend For Britain 's sake defend Our father , king , and friend God save the King !
</item 6>

<item 7>
God Save the Queen
National or royal anthem of Antigua and Barbuda ( royal ) Australia ( royal ) and its dependency of Norfolk Island ( national and royal ) The Bahamas ( royal )
Barbados ( royal ) Belize ( royal ) Canada ( royal ) Grenada ( royal ) Jamaica ( royal ) New Zealand ( national and royal ) and some of its dependencies ( Cook
Islands and Niue ( royal ) and Tokelau ( national and royal ) ) Saint Kitts and Nevis ( royal ) Mauritius ( royal ) 1968 - 1992 Solomon Islands ( royal ) Tuvalu
( royal ) United Kingdom ( national and royal ) , its Crown Dependencies and its overseas territories Also known as `` God Save the King '' ( when the monarch
is male ) Music Unknown composer Adopted September 1745 Audio sample `` God Save the Queen '' file help `` God Save the Queen '' ( alternatively `` God Save the
King '' , depending on the gender of the reigning monarch ) is the national or royal anthem in a number of Commonwealth realms , their territories , and the
British Crown dependencies . The author of the tune is unknown , and it may originate in plainchant ; but an attribution to the composer John Bull is sometimes
made .
</item 7>

<item 8>
God Save the Queen
William Hickson 's alternative version ( edit ) William Hickson 's alternative ( 1836 ) version includes the following verses , of which the first , third , and
fourth have some currency as they are appended to the National Anthem in the English Hymnal . The fourth verse was sung after the traditional first verse at the
Queen 's Golden Jubilee National Service of Thanksgiving in 2002 and during the raising of the Union Flag during the closing ceremonies of the 2008 Summer
Olympics . God bless our native land ! May Heav'n's protecting hand Still guard our shore : May peace her power extend , Foe be transformed to friend , And
Britain 's rights depend On war no more . O Lord , our monarch bless With strength and righteousness : Long may she reign : Her heart inspire and move With
wisdom from above ; And in a nation 's love Her throne maintain May just and righteous laws Uphold the public cause , And bless our Isle : Home of the brave and
free , Thou land of Liberty , We pray that still on thee Kind Heav'n may smile .
</item 8>

<item 9>
God Save the Queen
In April 2007 there was an early day motion , number 1319 , to the British Parliament to propose that there should be a separate England anthem : `` That this
House ... believes that all English sporting associations should adopt an appropriate song that English sportsmen and women , and the English public , would
favour when competing as England '' . An amendment ( EDM 1319A3 ) was proposed by Evan Harris that the song `` should have a bit more oomph than God Save The
Queen and should also not involve God . '' For more information see also : National anthem of England National anthem of Scotland Hen Wlad Fy Nhadau Londonderry
Air Use in other Commonwealth countries ( edit ) `` God Save the King / Queen '' was exported around the world via the expansion of the British Empire , serving
as each country 's national anthem . Throughout the Empire 's evolution into the Commonwealth of Nations , the song declined in use in most states which became
independent .
</item 9>

<item 10>
God Save the Queen
The first music proper , a performance of the National Anthem was programmed by Christopher Strachey on the Mark II Manchester Electronic Computer at same venue
, in 1951 . Later that year , short extracts of three pieces , the first being the National Anthem , were recorded there by a BBC outside broadcasting unit :
the other pieces being `` Ba Ba Black Sheep , and `` In the Mood '' . Researchers at the University of Canterbury , Christchurch restored the acetate master
disc in 2016 and the results may be heard on Soundcloud . Reception ( edit ) The philosopher and reformer Jeremy Bentham praised `` God Save the King '' in 1796
: `` the melody recommending itself by beauty to the most polished ears , and by its simplicity to the rudest ear . A song of this complexion , implanted by the
habit of half a century in the mass of popular sentiment , can not be refused a place in the inventory of the national blessings . '' Ludwig van Beethoven wrote
`` I have to show the English a little of what a blessing ' God Save the King ' is '' . Alex Marshall , the British author of Republic or Death !
</item 10>

<item 11>
God Save the Queen
Vive la reine ! There is a special Canadian verse in English which was once commonly sung in addition to the two standing verses : Our loved Dominion bless With
peace and happiness From shore to shore ; And let our Empire be Loyal , united , free , True to herself and Thee For evermore . New Zealand ( edit ) `` God Save
the Queen '' was the sole official national anthem until 1977 when `` God Defend New Zealand '' was added as a second . `` God Save the Queen '' is now most
often only played when the sovereign , governor - general or other member of the Royal Family is present , or on some occasions such as Anzac Day . In New
Zealand , the second more militaristic verse is sometimes replaced with Hickson 's verse `` Nor in this land alone ... '' ( often sung as `` Not in this land
alone '' ) , otherwise known as a `` Commonwealth verse '' .
</item 11>

<item 12>
God Save the Queen
Not in this land alone , But be God 's mercies known From shore to shore : Lord make the nations see That men should brothers be , And form one family The wide
world o'er Official peace version ( edit ) A less militaristic version of the song , titled `` Official peace version , 1919 '' , was first published in the
hymn book Songs of Praise in 1925 . This was `` official '' in the sense that it was approved by the British Privy Council in 1919 . However , despite being
reproduced in some other hymn books , it is largely unknown today . God save our gracious Queen ! Long live our noble Queen ! God save The Queen ! Send her
victorious Happy and glorious Long to reign over us God save the Queen ! One realm of races four Blest more and ever more God save our land ! Home of the brave
and free Set in the silver sea True nurse of chivalry God save our land ! Of many a race and birth From utmost ends of earth God save us all ! Bid strife and
hatred cease Bid hope and joy increase Spread universal peace God save us all !
</item 12>

<item 13>
God Save the Queen
Songs of Praise . Oxford University Press . Jump up ^ `` Forgotten National Anthem Sung at Halesowen Service '' . Black Country Bugle. 15 March 2007 . Retrieved
20 January 2017 . Source describes it as an `` unusual and little known version of the national anthem ... taken from the order of service for the blessing of
Halesowen 's borough charter ... on Sunday , 20 September 1936 . '' Jump up ^ Clark , Richard ( 1822 ) . An Account of the National Anthem Entitled God Save the
King ! . London . pp. 8 -- 9 . Jump up ^ Richards , Jeffrey ( 2002 ) . Imperialism and Music : Britain 1876 to 1953 . Manchester University Press . p. 90 . ISBN
0 - 7190 - 4506 - 1 .
</item 13>

<item 14>
God Save the Queen
Early day Motion 1319 '' . Edmi.parliament.uk . Retrieved 2014 - 02 - 12 . Jump up ^ `` Letter from Buckingham Palace to the Governor - General of New Zealand
'' . Archived from the original on 27 September 2007 . Retrieved 3 April 2007 . -- Royal assent that the two songs should have equal status Jump up ^
Commonwealth of Australia Gazette ; No . S 142 ; 19 April 1984 Jump up ^ `` National Anthem '' . Australian Government Department of Foreign Affairs and Trade .
Retrieved 24 July 2013 . Jump up ^ Department of Canadian Heritage . `` Ceremonial and Canadian Symbols Promotion > Royal anthem `` God Save the Queen '' `` .
Queen 's Printer for Canada . Retrieved 25 June 2010 . Jump up ^ MacLeod 2008 , pp.
</item 14>

<item 15>
God Save the Queen
Radio 4 and Radio 2 also play the National Anthem at 0700 and 0800 on the actual and official birthdays of the Queen and the birthdays of senior members of the
Royal Family . The UK 's national anthem usually prefaces The Queen 's Christmas Message ( although in 2007 it appeared at the end , taken from a recording of
the 1957 television broadcast ) , and important royal announcements , such as of royal deaths , when it is played in a slower , sombre arrangement . Other
British anthems ( edit ) Frequently , when an anthem is needed for one of the constituent countries of the United Kingdom -- at an international sporting event
, for instance -- an alternative song is used : England generally uses `` God Save the Queen '' , but `` Jerusalem '' , `` Rule , Britannia ! '' and `` Land of
Hope and Glory '' have also been used . At international test cricket matches , England has , since 2004 , used `` Jerusalem '' as the anthem . At international
rugby league matches , England uses `` God Save the Queen '' and also `` Jerusalem '' . At international rugby union and football matches , England uses `` God
Save the Queen '' .
</item 15>

<item 16>
God Save the Queen
Send him victorious Happy and glorious Long to reign over us God save the king ! Use in the United Kingdom ( edit ) See also : National anthem of England The
phrase `` God Save the King '' in use as a rallying cry to the support of the monarch and the UK 's forces `` God Save the Queen '' is the national anthem of
the United Kingdom of Great Britain and Northern Ireland . Like many aspects of British constitutional life , its official status derives from custom and use ,
not from Royal Proclamation or Act of Parliament . In general only one or two verses are sung , but on rare occasions three . The variation in the UK of the
lyrics to `` God Save the Queen '' is the oldest amongst those currently used , and forms the basis on which all other versions used throughout the Commonwealth
are formed ; though , again , the words have varied throughout these years . England has no official national anthem of its own ; `` God Save the Queen '' is
treated as the English national anthem when England is represented at sporting events ( though there are some exceptions to this rule , such as cricket where
Jerusalem is used ) .
</item 16>

<item 17>
God Save the Queen
It is the national anthem of the United Kingdom and one of two national anthems used by New Zealand since 1977 , as well as for several of the UK 's territories
that have their own additional local anthem . It is also the royal anthem -- played specifically in the presence of the monarch -- of all the aforementioned
countries , as well as Australia ( since 1984 ) , Canada ( since 1980 ) , Barbados and Tuvalu . In countries not previously part of the British Empire , the
tune of `` God Save the Queen '' has provided the basis for various patriotic songs , though still generally connected with royal ceremony . In the United
States , the melody is used for the patriotic song `` My Country , ' Tis of Thee '' . The melody is also used for the national anthem of Liechtenstein , `` Oben
am jungen Rhein '' . Beyond its first verse , which is consistent , `` God Save the Queen / King '' has many historic and extant versions . Since its first
publication , different verses have been added and taken away and , even today , different publications include various selections of verses in various orders .
In general , only one verse is sung .
</item 17>

<item 18>
God Save the Queen
Notes ( edit ) ^ Jump up to : `` National Anthem '' . The official website of The British Monarchy . Archived from the original on 2 September 2014 . Retrieved
21 August 2014 . Jump up ^ `` Isle of Man '' . nationalanthems.info . Archived from the original on 27 September 2010 . Retrieved 17 August 2010 . Jump up ^
MacLeod , Kevin S. ( 2008 ) , A Crown of Maples ( PDF ) ( 1 ed . ) , Ottawa : Queen 's Printer for Canada , p . I , ISBN 978 - 0 - 662 - 46012 - 1 , retrieved
25 June 2010 Jump up ^ `` United Kingdom - God Save the Queen '' . NationalAnthems.me . Retrieved 23 November 2011 . Jump up ^ cf . the versions in the hymn
books English Hymnal , Hymns Ancient and Modern , and Songs of Praise Jump up ^ `` Thatcher funeral : Her Majesty Queen Elizabeth II , Prince Philip arrive '' .
YouTube .
</item 18>

<item 19>
God Save the Queen
Since 1953 , the anthem is sometimes preceded by a fanfare composed by Gordon Jacob for the coronation of Queen Elizabeth II . Alternative British versions (
edit ) There have been several attempts to improve the song by rewriting the words . In the nineteenth century there was some lively debate about the national
anthem and , even then , verse two was considered to be slightly offensive . Notably , the question arose over the phrase `` scatter her enemies . '' Some
thought it placed better emphasis on the respective power of Parliament and the Crown to change `` her '' to `` our '' ; others pointed out that the theology
was somewhat dubious and substituted `` thine '' instead . Sydney G.R. Coles wrote a completely new version , as did Canon F.K. Harford . In 1836 , William
Edward Hickson wrote four alternative verses . The first , third , and fourth of these verses are appended to the National Anthem in the English Hymnal ( which
only includes verses one and three of the original lyrics ) .
</item 19>

<item 20>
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
</item 20>
=== END ITEM id=6c7e01b28c75f3b2 ===

=== ITEM id=7f91e6120212fedb ===
Gold sentences and facts:
Sentence 0:  It is an annual event hosted by the Department of Urology at the University of Virginia, and the Charlottesville Track Club.
  Fact 0.0: The event is an annual event.
  Fact 0.1: The event is hosted by the Department of Urology at the University of Virginia.
  Fact 0.2: The event is hosted by the Charlottesville Track Club.
Sentence 1: Panera Bread Company is an American chain of bakery-café fast casual restaurants in the United States and Canada.
  Fact 1.0: Panera Bread Company is an American chain.
  Fact 1.1: Panera Bread Company operates bakery-café fast casual restaurants.
  Fact 1.2: Panera Bread Company's restaurants are in the United States.
  Fact 1.3: Panera Bread Company's restaurants are in Canada.

Retrieved items:
<item 1>
Tudor's Biscuit World
Tudor's Biscuit World is a restaurant chain based in Huntington, West Virginia, most commonly found in West Virginia.

 Many West Virginia locations share a building with Gino's Pizza and Spaghetti, although the chain is more extensive than Gino's (which is exclusive to West
Virginia), having locations in southern Ohio, eastern Kentucky, and southwestern Virginia.

 In 2016 a franchise was opened in Panama City, Florida.

 Tudor's serves biscuits, biscuit sandwiches, homestyle breakfasts and dinners, muffins, and several side dishes.

 The chain was originally based in Charleston, West Virginia and many of the biscuit sandwiches are named for sports teams of interest in that area, including
teams at Marshall University, West Virginia University, and The University of Charleston.
</item 1>

<item 2>
Americana Manhasset
International fashion designer labels and luxury goods companies—Hermes, Dior, Cartier, Bottega Veneta, Chanel, Fendi, Gucci, Louis Vuitton, MaxMara, Celine,
Tiffany & Co., and Prada—maintain a total of more than 60 retail stores and restaurants on a 220000 sqft site surrounded by gardens designed by Oheme van
Sweden.

 Peter Marino is Americana Manhasset's master architect.
</item 2>

<item 3>
Captain D's
Captain D’s is a U.S.-based chain of fast casual restaurants specializing in seafood.

 Captain D’s serves a wide variety of seafood that includes freshly prepared entrees and the company’s signature hand batter dipped fish, which is freshly
prepared.

 The restaurants also offer premium-quality grilled items such as shrimp and salmon, as well as hushpuppies, desserts and freshly brewed Southern-style sweet
tea.
</item 3>

<item 4>
McAlister's Deli
McAlister's Deli is an American chain of fast casual restaurants founded in 1989 in Oxford, Mississippi by retired dentist Dr. Don Newcomb.

 There are currently over 400 locations in 26 states, ranging from Virginia in the East to Florida in the South to Arizona in West to Michigan in the North.

 The menu includes deli sandwiches, "Texas-size" spuds (baked potatoes), soups, salads, and desserts, as well as catering items such as sandwich trays and boxed
lunches.

 The chain is also known for its McAlister's Famous Sweet Tea, which is available by the glass or by the gallon.
</item 4>

<item 5>
William D. Steers
Dr. William D. Steers, August 19, 1955 – April 10, 2015, was a Paul Mellon professor and Chair of the Department of Urology at the School of Medicine of the
University of Virginia.

 Dr. Steers is past President of the American Board of Urology (ABU) and Editor of the "Journal of Urology".

 In 2003, the University of Virginia awarded Dr. Steers the Hovey Dabney Professorship.

 In 2004 Dr. Steers initiated the Charlottesville Men’s Four Miler road race in Virginia to raise funds for men’s health.

 Dr. Steers was a viticulturist aficionado, he co-owned Well Hung Vineyard in Charlottesville.

 He also authored YOURometer an iPhone app.

 used to record urological related symptoms.
</item 5>

<item 6>
Chipotle Mexican Grill
Chipotle Mexican Grill, Inc. ( ) is an American chain of fast casual restaurants in the United States, United Kingdom, Canada, Germany, and France, specializing
in tacos and Mission-style burritos. Its name derives from "chipotle", the Nahuatl name for a smoked and dried jalapeño chili pepper.

 The company trades on the New York Stock Exchange under the ticker symbol CMG.
</item 6>

<item 7>
Chefette
Chefette Restaurants is the largest fast food restaurant chain based in the Caribbean island nation of Barbados.

 Currently operating throughout the island in 14 locations, Chefette is known for its broasted chicken meals as well as a local curried-'meat + vegetable'
(similar to the European Gyro) roll-up or wrap, locally known as a roti.

 Chefette was founded by a Trinidadian businessman named Assad John Haloute, who migrated to Barbados in 1971.

 In 1972, he opened the first Chefette Restaurant at Fontabelle, St. Michael.

 As the success of the chain grew over the next three decades, the restaurant chain continued its expansion.

 The company's trademark colours are yellow and purple.
</item 7>

<item 8>
List of fast food restaurant chains
The following is a list of notable current and former fast food restaurant chains, as distinct from fast casual restaurants (see List of casual dining
restaurant chains), coffeehouses (see List of coffeehouse chains), ice cream parlors (see List of ice cream parlor chains), and pizzerias (see List of pizza
chains).
</item 8>

<item 9>
Aladdin's Eatery
Aladdin's Eatery is a chain of franchised restaurants in the American Midwest and South-East, specializing in Lebanese cuisine.

 Adapted to American tastes, the sites are fast casual restaurants that also offer take out.
</item 9>

<item 10>
Panera Bread
Panera Bread Company is an American chain of bakery-café fast casual restaurants in the United States and Canada.

 Its headquarters are in Sunset Hills, Missouri, a suburb of St. Louis, and operates as Saint Louis Bread Company in the St. Louis metropolitan area.

 Offerings include soups, salads, pasta, sandwiches, specialty drinks, and bakery items.
</item 10>

<item 11>
Bill Steers Men's 4-Miler
The Bill Steers Men's 4-Miler (formerly Charlottesville Men's Four Miler) is the only all men's run in the Charlottesville area.

 The race was rededicated as a tribute to William D. Steers in 2015.

 It is an annual event hosted by the Department of Urology at the University of Virginia, and the Charlottesville Track Club.

 The event has also been sponsored by Panera Bread, BMW of Charlottesville, Starbucks, Pepsi and the City of Charlottesville.

 The City of Charlottesville also hosts the Women's Four Miler to benefit the UVA Cancer Center Breast Care Program.

 The event, held continuously since 2004, was conceived by William D. Steers with the purpose of raising awareness on men's health issues; to encourage men to
take control of their health, and become more physically active.
</item 11>

<item 12>
Speedway Motorsports
Speedway Motorsports, Inc. (SMI) is an American corporation that owns and manages racing facilities that host NASCAR, IndyCar Series, NHRA, World of Outlaws and
other motor racing series.

 The company's headquarters are located at Charlotte Motor Speedway, in the suburbs of Charlotte, NC.

 SMI owns nine racing facilities with a combined seating capacity of approximately 885,000.

 In addition to operating racetracks, SMI owns Performance Racing Network (PRN), U.S. Legends Cars International, and co-owns Motorsports Authentics.
</item 12>

<item 13>
Santa Barbara International Marathon
The Santa Barbara International Marathon and Half Marathon is an annual race that takes place in Goleta, California and Santa Barbara, California.

 The inaugural race was on December 6, 2009.

 For the last five years the Santa Barbara City College has been the official host for the finish line and general operations.

 Rusty and June Snow are the co-directors of the race with Dan Campbell as the technical director.

 The Snow's moved from the East Coast and wanted to bring a marathon to Santa Barbara.

 After a few years of getting the race approved and organized it was finally set to happen in 2009, Rusty Snow states, “I learned to be stubborn from running
marathons.”

 The Santa Barbara International Marathon course serves as a Boston Marathon qualifier.
</item 13>

<item 14>
1982 U.S. Pro Indoor – Doubles
Marty Riessen and Sherwood Stewart were the defending champions, but Riessen did not participate this year.

 Stewart partnered Ferdi Taygan, finishing runner-up.
</item 14>

<item 15>
Brian MacLaren
Brian MacLaren (born 21 December 1943) is a Canadian sprinter.

 He competed in the men's 400 metres at the 1972 Summer Olympics.

 He finished second in the 1967 Pan American Games 4 × 400 metres relay (with Bill Crothers, Ross MacKenzie, and Robert McLaren) and third in the 1967 Pan
American Games 800 metres.

 He won a silver medal in the 1966 British Empire and Commonwealth Games 4 x 440 yards relay with Don Domansky, Ross MacKenzie and Bill Crothers.
</item 15>

<item 16>
Gino's Hamburgers
Gino's Hamburgers was a fast-food restaurant chain founded in Baltimore, Maryland, by Baltimore Colts defensive end Gino Marchetti and running back Alan Ameche,
along with their close friend Louis Fischer, in 1957.

 A new group of restaurants under the Gino's name involving some of the principals of the original chain was started in 2010.
</item 16>

<item 17>
Field Enterprises
Field Enterprises was a private holding company founded on August 31, 1944, by Marshall Field III and others whose main asset was the "Chicago Sun".

 That same year the company acquired the book publishers Simon & Schuster and Pocket Books.
</item 17>

<item 18>
Terry Baker
Terry Wayne Baker (born May 5, 1941) is a former American football and basketball player.

 He played college football and college basketball at the Oregon State University.

 He played as a quarterback for the Oregon State Beavers football team from 1960 to 1962, winning the Heisman Trophy as senior.

 In the spring of his senior year, he played in the Final Four of the 1963 NCAA Men's Division I Basketball Tournament with the Oregon State Beavers men's
basketball team.

 To date, he is the only athlete to win a Heisman Trophy and play in the Final Four.

 Baker was the first overall pick in the 1963 NFL draft and played with the Los Angeles Rams of the National Football League (NFL) from 1963 to 1965.

 He then played for one season in the Canadian Football League (CFL) with the Edmonton Eskimos, in 1966.

 Baker was inducted into the College Football Hall of Fame in 1982.
</item 18>

<item 19>
Papa Murphy's
Papa Murphy's, a business based in Vancouver, Washington, United States, is a take-and-bake pizza company.

 It began in 1995 as the merger of two take-and-bake pizza companies: Papa Aldo's Pizza (founded in 1981) and Murphy's Pizza (founded in 1981).

 The company and its franchisees operate more than 1,300 outlets in the United States and Canada.

 Papa Murphy's is the fifth-largest pizza chain in the United States.
</item 19>

<item 20>
Team Hole in the Wall
Team Hole in the Wall is an athletic fundraising initiative managed by the Hole in the Wall Gang Camp.

 Amateur athletes join up to raise a specified amount of funds and receive entrance to a marathon, bike ride or other athletic event in support of seriously ill
children served by The Hole in the Wall Gang Camp or one of its associated camps around the world.

 Established in 2005, Team Hole in the Wall offers entrance into more than two dozen marathons and cycling events, including the New York City Marathon, Boston
Marathon and AngelRide cycling event in Connecticut.

 New Canaan resident and Newman's Own Vice President of Marketing Michael “Mike” Havard ran in the ING New York City Marathon prior to 2004, but in that year he
decided to use his participation to raise funds for The Hole in the Wall Gang Camp, raising nearly $40,000.

 The next year, he served as captain of the first Team Hole in the Wall team of 40 runners, raising $150,000.

 The number of Team Hole in the Wall members and events has risen each year since.

 In 2010, more than 1,800 Team Hole in the Wall members are expected to participate in 20 athletic events.
</item 20>
=== END ITEM id=7f91e6120212fedb ===

=== ITEM id=7782ff8877919e37 ===
Gold sentences and facts:
Sentence 0: The Homestead Acts were several United States federal laws that gave an applicant ownership of land , typically called a `` homestead , '' at no cost . In all , more than 270 million acres of public land , or nearly 10 % of the total area of the U.S. , was given away free to 1.6 million homesteaders ; most of the homesteads were west of the Mississippi River .
  Fact 0.0: The Homestead Acts were several United States federal laws.
  Fact 0.1: The Homestead Acts gave an applicant ownership of land.
  Fact 0.2: The land given under the Homestead Acts is typically called a homestead.
  Fact 0.3: The land was given at no cost.
  Fact 0.4: More than 270 million acres of public land were given away free under the Homestead Acts.
  Fact 0.5: The 270 million acres of public land were nearly 10% of the total area of the U.S.
  Fact 0.6: The public land was given away free to 1.6 million homesteaders.
  Fact 0.7: Most of the homesteads were west of the Mississippi River.
Sentence 1: An extension of the Homestead Principle in law , the Homestead Acts were an expression of the `` Free Soil '' policy of Northerners who wanted individual farmers to own and operate their own farms , as opposed to Southern slave - owners who wanted to buy up large tracts of land and use slave labor , thereby shutting out free white men .
  Fact 1.0: The Homestead Acts were an extension of the Homestead Principle in law.
  Fact 1.1: The Homestead Acts were an expression of the 'Free Soil' policy of Northerners.
  Fact 1.2: Northerners with the Free Soil policy wanted individual farmers to own and operate their own farms.
  Fact 1.3: Southern slave-owners, as opposed to Northerners, wanted to buy up large tracts of land.
  Fact 1.4: Southern slave-owners wanted to use slave labor on large tracts of land.
  Fact 1.5: Southern slave-owners' land purchases would shut out free white men.

Retrieved items:
<item 1>
Homestead Acts
Some scholars believe the acreage limits were reasonable when the act was written , but reveal that no one understood the physical conditions of the plains .
According to Hugh Nibley , much of the rain forest west of Portland , Oregon was acquired by the Oregon Lumber Company by illegal claims under the Act .
Nonetheless , in 1995 , a random survey of 178 members of the Economic History Association found that 70 percent of economists and 84 percent of economic
historians disagreed that `` Nineteenth - century U.S. land policy , which attempted to give away free land , probably represented a net drain on the productive
capacity of the country . '' Related Acts in other countries ( edit ) Canada ( edit ) Similar laws were passed in Canada : The Legislative Assembly of Ontario
passed The Free Grants and Homestead Act in 1868 , which introduced a conditional scheme to an existing free grant plan previously authorized by the Province of
Canada in The Public Lands Act of 1860 .
</item 1>

<item 2>
Homestead Acts
They had to live there for five years , build a house and cultivate a third of the land , if already open , or a fifth if bush had to be cleared . The land was
forfeited if they did n't clear enough bush . This contributed to rapid deforestation . Elsewhere in the British Empire ( edit ) Similar in intent , the British
Crown Lands Acts were extended to several of the Empire 's territories , and many are still in effect , to some extent , today . For instance , the Australian
selection acts were passed in the various Australian colonies following the first , in 1861 , in New South Wales . In popular Culture ( edit ) Laura Ingalls
Wilder 's Little House on the Prairie series describes her father and family claiming a homestead in Kansas , and later Dakota Territory . Willa Cather 's
novels , O Pioneers ! and My Ántonia , feature families homesteading on the Great Plains . Oscar Micheaux 's novel , The Homesteader : a Novel ( 1917 ) , is a
semi-autobiographical story of an African American homesteader in South Dakota shortly after the turn of the 20th century .
</item 2>

<item 3>
Westward Expansion Trails
Unlike the more northern routes , pioneer wagons could travel year round , mountain passes not being blocked by snows , however it had the disadvantage of
summer heat and lack of water in the desert regions through which it passed in New Mexico Territory and the Colorado Desert of California . Subsequently , it
was a route of travel and commerce between the eastern United States and California . Many herds of cattle and sheep were driven along this route and it was
followed by the San Antonio - San Diego Mail Line in 1857 -- 1858 and then the Butterfield Overland Mail from 1858 -- 1861 . In 1846 , General Stephen Watts
Kearny and his dragoons with their scout Kit Carson found the route . One year later , Colonel Philip St. George Cooke and the Mormon Battalion followed Kearny
's route establishing the first wagon road . This wagon road became known as Cooke 's Wagon Road , or Sonora Road , until the discovery of gold brought a flood
of Americans westward in 1849 . The discovery of the Tucson Cutoff later that year shortened the route bringing it fully within the territory of the United
States .
</item 3>

<item 4>
Homestead Acts
The Free Soil Party of 1848 -- 52 , and the new Republican Party after 1854 , demanded that the new lands opening up in the west be made available to
independent farmers , rather than wealthy planters who would develop it with the use of slaves forcing the yeomen farmers onto marginal lands . Southern
Democrats had continually fought ( and defeated ) previous homestead law proposals , as they feared free land would attract European immigrants and poor
Southern whites to the west . After the South seceded and their delegates left Congress in 1861 , the Republicans and other supporters from the upper South
passed a homestead act . The intent of the first Homestead Act , passed in 1862 , was to liberalize the homesteading requirements of the Preemption Act of 1841
. Its leading advocates were Andrew Johnson , George Henry Evans and Horace Greeley . The homestead was an area of public land in the West ( usually 160 acres
or 65 ha ) granted to any US citizen willing to settle on and farm the land for at least five years .
</item 4>

<item 5>
Westward Expansion Trails
American trade with Northern Mexico created the Santa Fe Trail between St. Louis and Santa Fe following an 18th - century route pioneered by the Spanish Empire
. From Santa Fe , American traders followed the old El Camino Real de Tierra Adentro southward to Chihuahua by way of El Paso del Norte . The Old Spanish Trail
from Santa Fe , in Mexican New Mexico Territory to Los Angeles , in Mexican Alta California , developed in 1829 - 1830 to support the trade of New Mexican wool
products for California horses and mules and carried parties of fur traders and emigrants from New Mexico to Southern California . Following the trails
pioneered by fur traders , the Oregon Trail from Independence , Missouri to the Oregon Territory developed crossing the central Great Plains , Rocky Mountains
and northern Great Basin . Branching off from that route , some settlers traveled southwestward on the California Trail from Fort Hall , Oregon Territory to
Sutters Fort , in Mexican Alta California . Also branching off to the south was the Mormon Trail from Nauvoo , Illinois to Salt Lake City , Utah Territory .
</item 5>

<item 6>
Westward Expansion Trails
It was the only practical way for settlers in wagons without tools , livestock , or supplies to cross the mountains and usually thought critical to the
colonization of the American West . Some of the first to travel the Oregon Trail were Christian missionaries , members of the Methodist Episcopal Church who
established the Methodist Mission in 1834 . Even though they did n't make many converts , they were impressed by the short amount of time needed to reach the
Pacific Coast . Rumors about how the sun always shone there and wheat grew as tall as a man attracted American settlers . American settlers began following the
trail in 1841 , with the first recorded colonist wagon traingroup being the 1843 `` Great Migration '' of about 900 colonists , led by Marcus Whitman . The
Provisional Government of Oregon was established by such colonists in 1843 , generally limited to the Willamette Valley . The Oregon Treaty of 1846 divided the
Oregon Country between Great Britain and the United States , mostly along the 49th parallel . The Territory of Oregon was established shortly afterwards , in
1848 , and over 12,000 American settlers made the journey there during the decade .
</item 6>

<item 7>
Westward Expansion Trails
After the end of the Mexican -- American War in 1849 , vast new American conquests again enticed mass immigration . Legislation like the Donation Land Claim Act
and significant events like the California Gold Rush further lured colonists to travel overland to the west . Two major wagon - based transportation networks ,
one typically starting in Missouri and the other in the Mexican province of Santa Fe de Nuevo México , served the majority of migrants during the era of
westward expansion . Three of the Missouri - based routes -- the Oregon , Mormon , and California Trails -- were collectively known as the Emigrant Trails .
Historians have estimated at least 500,000 emigrants used these three trails between 1843 and 1869 , and despite growing competition from transcontinental
railroads , some use even continued into the early 20th century . The major southern routes were the Santa Fe Trail , the Southern Emigrant Trail , and the Old
Spanish Trail , as well as its wagon road successor the Mormon Road , a southern spur of the California Trail used in the winter that also made use of the
western half of the Old Spanish Trail .
</item 7>

<item 8>
Westward Expansion Trails
From their labors arose the State of Deseret , later to become the Utah Territory , and finally the State of Utah . The Mormon pioneers shared similar
experiences with others traveling west : the drudgery of walking hundreds of miles , suffocating dust , violent thunderstorms , mud , temperature extremes , bad
water , poor forage , sickness , and death . They recorded their experiences in journals , diaries , and letters . The Mormons , however , were a unique part of
this migration . Their move to the Valley of the Great Salt Lake was a response to their violent expulsion from Missouri and Illinois . As it was also motivated
by a desire to maintain a religious and cultural identity it was necessary to find an isolated area where they could permanently settle and practice their
religion in peace . Southern Emigrant Trail ( edit ) Main article : Southern Emigrant Trail The Southern Emigrant Trail was a major land route for immigration
into California from the eastern United States that followed the Santa Fe Trail to New Mexico during the California Gold Rush .
</item 8>

<item 9>
Westward Expansion Trails
Westward expansion trails - wikipedia Westward expansion trails Jump to : navigation , search This article needs additional citations for verification . Please
help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( March 2013 ) ( Learn how and when to
remove this template message ) In the American Old West , overland trails were popular means of travel used by pioneers and immigrants throughout the 19th
century and especially between 1830 and 1870 as an alternative to sea and railroad transport . These immigrants began to settle various regions of North America
west of the Great Plains as part of the mass overland migrations of the mid-19th century . Settlers emigrating from the eastern United States were spurred by
various motives , among them religious persecution , economic incentives , and the prospect of new wealth and new freedoms in what was then a largely unspoiled
and unregulated country . By the 1840s , several popular and well - established routes had been blazed through the continental interior to destinations in the
far west , including the Oregon Trail , California Trail , and Mormon Trail .
</item 9>

<item 10>
Homestead Acts
He is the last person to receive title to land claimed under the Homestead Acts . Criticism ( edit ) The homestead acts were much abused . Although the intent
was to grant land for agriculture , in the arid areas east of the Rocky Mountains , 640 acres ( 260 ha ) was generally too little land for a viable farm ( at
least prior to major federal public investments in irrigation projects ) . In these areas , people manipulated the provisions of the act to gain control of
resources , especially water . A common scheme was for an individual , acting as a front for a large cattle operation , to file for a homestead surrounding a
water source , under the pretense that the land was to be used as a farm . Once the land was granted , other cattle ranchers would be denied the use of that
water source , effectively closing off the adjacent public land to competition . That method was also used by large businesses and speculators to gain ownership
of timber and oil - producing land . The federal government charged royalties for extraction of these resources from public lands .
</item 10>

<item 11>
Westward Expansion Trails
From their confluence there the combined trails followed in succession the Platte , North Platte , and Sweetwater rivers westward across the full widths of
Nebraska and Wyoming , and crossed the continental divide south of the Wind River Range through South Pass in southwestern Wyoming . The most common vehicle for
Oregon and California - bound settlers was a covered wagon pulled by a team of oxen or mules ( which were greatly preferred for their endurance and strength
over horses ) in the dry semi-arid terrain common to the high plains in the heat of summer . In later years , following the advice of Brigham Young , many
Mormon emigrants made the crossing to Utah with handcarts . For all emigrants , the scarcity of potable water and fuel for fires was a common brutal challenge
on the trip , which was exacerbated by the wide ranging temperature changes common to the mountain highlands and high plains where a daylight reading in the
eighties or nineties can drop precipitously to a frigid seeming nighttime temperature in the low 40s . In many treeless areas , buffalo chips were the most
common source of fuel .
</item 11>

<item 12>
Westward Expansion Trails
In many treeless areas , buffalo chips were the most common source of fuel . Routes of the California , Mormon and Oregon Trails west of the Rocky Mountains
During the Mexican -- American War , the wagon to California road known as Cooke 's Wagon Road , or Sonora Road , was built across Nuevo Mexico , Sonora and
Alta California from Santa Fe , New Mexico to San Diego . It crossed what was then the northernmost part of Mexico until the 1853 Gadsden Purchase . During the
California Gold Rush the routes to California used were increased by the Siskiyou Trail from Oregon . In the south the forty - niners used the Cooke Wagon Road
, until some found a short cut , the Tucson Cutoff . This route , not closed to travel in winter , permitted travelers coming to New Mexico Territory on the
Santa Fe Trail or on the San Antonio - El Paso Road developed in 1849 , across West Texas to El Paso where it followed the El Camino Real de Tierra Adentro
north to link up to the Cooke 's Wagon Road / Southern Emigrant Trail at the cutoff through the San Diego Crossing .
</item 12>

<item 13>
Homestead Acts
History ( edit ) Donation land claim Act of 1850 ( edit ) Main article : Donation Land Claim Act The Donation Land Claim Act allowed settlers to claim land in
the Oregon Territory , then including the modern states of Washington , Oregon , Idaho and parts of Wyoming . Settlers were able to claim 320 or 640 acres of
land for free between 1850 and 1854 , and then at a cost of $1.25 per acres until the law expired in 1855 . Homestead Act of 1862 ( edit ) Certificate of
homestead in Nebraska given under the Homestead Act , 1862 Wikisource has original text related to this article : Homestead Act ( 1862 ) The `` yeoman farmer ''
ideal of Jeffersonian democracy was still a powerful influence in American politics during the 1840 -- 1850s , with many politicians believing a homestead act
would help increase the number of `` virtuous yeomen '' .
</item 13>

<item 14>
Homestead Acts
The federal government charged royalties for extraction of these resources from public lands . On the other hand , homesteading schemes were generally pointless
for land containing `` locatable minerals , '' such as gold and silver , which could be controlled through mining claims under the Mining Act of 1872 , for
which the federal government did not charge royalties . The government developed no systematic method to evaluate claims under the homestead acts . Land offices
relied on affidavits from witnesses that the claimant had lived on the land for the required period of time and made the required improvements . In practice ,
some of these witnesses were bribed or otherwise colluded with the claimant . Although not necessarily fraud , it was common practice for the eligible children
of a large family to claim nearby land as soon as possible . After a few generations , a family could build up a sizable estate . The homesteads were criticized
as too small for the environmental conditions on the Great Plains ; a homesteader using 19th - century animal - powered tilling and harvesting could not have
cultivated the 1500 acres later recommended for dry land farming .
</item 14>

<item 15>
Homestead Acts
) Caddo Cocopah Comanche Crow Dakota Five Civilized Tribes Hidatsa Hopi Hualapai Kickapoo Kiowa Ktunaxa Kumeyaay Lakota Mandan Maricopa Modoc Mohave Navajo Nez
Perce Nootka ( Nuu - chah - nulth ) Paiute Pawnee Pend d'Oreilles Pima Pueblo Shoshone Sioux Tohono O'odham Tonkawa Umpqua Ute Washoe Yaqui Yavapai Yuma (
Quechan ) Frontier culture American bison Barbed wire Boot Hill Cattle drive Cowboy poetry Cattle rustling Cow town Fast draw Ghost town Gunfights Homesteading
Land rush Manifest destiny Moonshine One - room schoolhouse Rodeo Stagecoach Train robbery Vigilante justice Western saloon Tack piano Westward expansion Wild
West shows Transport and trails Barlow Road Bozeman Trail Butterfield Trail California Trail Chisholm Trail Great Platte River Road Great Western Cattle Trail
Lolo Pass Meek Cutoff Mormon Trail Oregon Trail Pony Express Santa Fe Trail Southern Emigrant Trail Tanner Trail First Transcontinental Railroad Folklore Dead
man 's hand Dime novel John Henry Johnny Kaw
</item 15>

<item 16>
Homestead Acts
Any adult who had never taken up arms against the U.S. government could apply . Women and immigrants who had applied for citizenship were eligible . The 1866
Act explicitly included black Americans and encouraged them to participate , but rampant discrimination slowed black gains . Historian Michael Lanza argues that
while the 1866 law pack was not as beneficial as it might have been , it was part of the reason that by 1900 one fourth of all Southern black farmers owned
their own farms . Several additional laws were enacted in the latter half of the 19th and early 20th centuries . The Southern Homestead Act of 1866 sought to
address land ownership inequalities in the south during Reconstruction . The Timber Culture Act of 1873 granted land to a claimant who was required to plant
trees -- the tract could be added to an existing homestead claim and had no residency requirement . The Kinkaid Amendment of 1904 granted a full section ( 640
acres ) to new homesteaders settling in western Nebraska .
</item 16>

<item 17>
Homestead Acts
Tanner Trail First Transcontinental Railroad Folklore Dead man 's hand Dime novel John Henry Johnny Kaw Lone Ranger Long Tom 's treasure Lost Dutchman 's Gold
Mine Lost Ship of the Desert Montezuma 's treasure Paul Bunyan Pecos Bill Seven Cities of Gold Gold rushes Black Hills Gold Rush California Gold Rush
Confederate Gulch and Diamond City Klondike Gold Rush Pike 's Peak Gold Rush Gunfights Battle of Coffeyville Battle of Lincoln Frisco shootout Gunfight at the
O.K.
</item 17>

<item 18>
Westward Expansion Trails
Some travelers complained that they sometimes had to stop early in the day in order to find a good campsite ahead of the crowd . Others spoke of the need to
wear masks for protection against the dust kicked up by the heavy traffic . California Trail ( edit ) Main article : California Trail The main route of the
California Trail branched from the Oregon Trail west of Fort Hall , as immigrants went on forward going southwestward into present - day Nevada , then down
along the Humboldt River to the Sierra Nevada . The California Trail came into heavy use after the California Gold Rush enticed over 250,000 gold - seekers and
farmers to travel overland the gold fields and rich farmlands of California during the 1840s and 1850s . Today , more than 1,000 miles of trail ruts and traces
can still be seen in the vast undeveloped lands between Capers Wyoming and the West Coast , reminders of the sacrifices , struggles , and triumphs of early
American travelers and settlers . More than 240 historic sites along the trail will eventually be available for public use and interpretation . Early emigrants
once called the California Trail an elephant , due to the difficult journey .
</item 18>

<item 19>
Westward Expansion Trails
During the twenty - five years 1841 -- 1866 , 250,000 to 650,000 people `` pulled up stakes , '' and headed west along these trails . About one - third
immigrated to Oregon , one - third to California and one - third to Utah , Colorado , and Montana . Although it is often stated that the Northern trails began
in certain cities on the Missouri River , emigrants following any of the three trails typically left from one of three `` jumping off '' points on the Missouri
's steamboat serviced river ports : Independence , Missouri or Saint Joseph , Missouri , or Council Bluffs , Iowa . ( Once known as Kanesville , Iowa until 1852
; after river dredging in the early 1850s , the latter town at the Missouri - Platte confluence became the most common departure point since it was close in
proximity to the River Platte -- along which the eastern trails ascend to South Pass above Fort Laramie. ) The trails from these cities ( and several others )
converged in the mostly empty flatlands of central Nebraska near present - day Kearney , in the vicinity of Fort Kearney .
</item 19>

<item 20>
Homestead Acts
Contents ( hide ) 1 Background 2 History 2.1 Donation Land Claim Act of 1850 2.2 Homestead Act of 1862 2.3 Southern Homestead Act of 1866 2.4 Timber Culture Act
of 1873 2.5 Kinkaid Amendment of 1904 2.6 Enlarged Homestead Act of 1909 2.7 Stock - Raising Homestead Act of 1916 2.8 Subsistence Homesteads provisions under
the New Deal -- 1930 3 Homesteading requirements 4 In practice 5 End of homesteading 6 Criticism 7 Related acts in other countries 7.1 Canada 7.2 New Zealand
7.3 Elsewhere in the British Empire 8 In popular culture 9 See also 10 Notes 11 References 12 Further reading 13 External links Background ( edit ) Land - grant
laws similar to the Homestead Acts had been proposed by northern Republicans before the Civil War , but had been repeatedly blocked in Congress by southern
Democrats who wanted western lands open for purchase by slave - owners .
</item 20>
=== END ITEM id=7782ff8877919e37 ===
