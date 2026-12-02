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

This file has 5 items.

=== ITEM id=def52c3e8cd19235 ===
Gold sentences and facts:
Sentence 0: Psychopsis, abbreviated Psychp in horticultural trade, is a genus of 5 known species of orchids native to northern South America, Central America and Trinidad.
  Fact 0.0: Psychopsis is abbreviated Psychp in horticultural trade.
  Fact 0.1: Psychopsis is a genus of 5 known species of orchids.
  Fact 0.2: Psychopsis orchids are native to northern South America.
  Fact 0.3: Psychopsis orchids are native to Central America.
  Fact 0.4: Psychopsis orchids are native to Trinidad.
Sentence 1: Aubrieta (commonly known as Aubretia) is a genus of about 12 species of flowering plants in the cabbage family Brassicaceae.
  Fact 1.0: Aubrieta is commonly known as Aubretia.
  Fact 1.1: Aubrieta is a genus of about 12 species of flowering plants.
  Fact 1.2: Aubrieta is in the cabbage family Brassicaceae.

Retrieved items:
<item 1>
Cassytha
Cassytha is a genus of some two dozen species of obligately parasitic vines in the family Lauraceae.

 Superficially, and in some aspects of their ecology, they closely resemble plants in the unrelated genus "Cuscuta", the dodders.

 When fruit and flowers are absent in the field, the physical resemblance is so close that few people without technical training can tell them apart.

 In this respect and in their ecology the two genera present a spectacular example of convergent evolution.

 In its divergence from habits typical of the Lauraceae, "Cassytha" also presents examples of mosaic evolution
</item 1>

<item 2>
Lamiaceae
or Labiatae is a family of flowering plants commonly known as the mint or deadnettle family.

 Many of the plants are aromatic in all parts and include widely used culinary herbs, such as basil, mint, rosemary, sage, savory, marjoram, oregano, hyssop,
thyme, lavender, and perilla.

 Some species are shrubs, trees (such as teak), or, rarely, vines.

 Many members of the family are widely cultivated, not only for their aromatic qualities but also their ease of cultivation, since they are readily propagated
by stem cuttings.

 Besides those grown for their edible leaves, some are grown for decorative foliage, such as "Coleus".

 Others are grown for seed, such as "Salvia hispanica" (chia), or for their edible tubers, such as "Plectranthus edulis", "Plectranthus esculentus",
"Plectranthus rotundifolius", and "Stachys affinis" (Chinese artichoke).
</item 2>

<item 3>
Cassiope
Cassiope is a genus of 9-12 small shrubby species in the family Ericaceae.

 They are native to the Arctic and north temperate montane regions.

 The genus is named after Cassiopeia of Greek mythology.

 Common names, shared with several other similar related genera, include heather and heath.

 They have scale-like leaves lying against the stems, and produce solitary bell-shaped flowers in late spring.

 Though hardy, flowers can be damaged by late frosts.
</item 3>

<item 4>
Arnebia
Arnebia is a genus of flowering plants in the family Boraginaceae.
</item 4>

<item 5>
Huernia
The genus Huernia (family Apocynaceae, subfamily Asclepiadoideae) consists of stem succulents from Eastern and Southern Africa, first described as a genus in
1810.

 The flowers are five-lobed, usually somewhat more funnel- or bell-shaped than in the closely related genus "Stapelia", and often striped vividly in contrasting
colours or tones, some glossy, others matt and wrinkled depending on the species concerned.

 To pollinate, the flowers attract flies by emitting a scent similar to that of carrion.

 The genus is considered close to the genera "Stapelia" and "Hoodia".

 The name is in honour of Justin Heurnius (1587–1652) a Dutch missionary who is reputed to have been the first collector of South African Cape plants.

 His name was actually mis-spelt by the collector.
</item 5>

<item 6>
Aubrieta
Aubrieta (commonly known as Aubretia) is a genus of about 12 species of flowering plants in the cabbage family Brassicaceae.

 The genus is named after Claude Aubriet, a French flower-painter.

 It originates from southern Europe east to central Asia but is now a common garden escape throughout Europe.

 It is a low, spreading plant, hardy, evergreen and perennial, with small violet, pink or white flowers, and inhabits rocks and banks.

 It prefers light, well-drained soil, is tolerant of a wide pH range, and can grow in partial shade or full sun.
</item 6>

<item 7>
Abrus
Abrus is a genus of flowering plants in the pea family, Fabaceae and the only genus found in the tribe Abreae.

 It contains, 13–18 species, but is best known for a single species, Jequirity ("A. precatorius").

 The highly toxic seeds of that species are used to make jewellery.
</item 7>

<item 8>
Traubiinae
Traubiinae is a subtribe of plants classified under the tribe Hippeastreae.

 It belongs to the subfamily Amaryllidoideae of the Amaryllis family (Amaryllidaceae).
</item 8>

<item 9>
Aizoaceae
Aizoaceae (the fig-marigold family) is a large family of dicotyledonous flowering plants containing 135 genera and about 1900 species.

 They are commonly known as stone plants or carpet weeds.

 They are often called vygies in South Africa and New Zealand.

 Species that resemble stones or pebbles are sometimes called mesembs.

 Several species are known as ice plants because of the glistening globular bladder cells covering their stems, fruit and leaves, "... they sparkle like ice
crystals."
</item 9>

<item 10>
Genoplesium
Genoplesium commonly known as midge orchids, is a genus of about 50 species of flowering plants in the orchid family, Orchidaceae and is found in Australia, New
Zealand and New Caledonia.

 Midge orchids are terrestrial herbs with a single leaf at the base of the plant.

 They are similar to orchids in the genus "Prasophyllum" in that plants without flowers have a hollow, onion-like leaf.

 The flowers are small but often scented and attractive to their insect pollinators.

 There is disagreement about which species belong to this genus and some taxonomists suggest that most belong in the genus "Corunastylis".
</item 10>

<item 11>
Dregea
Dregea is a genus of vines in the Apocynaceae, first described as a genus with this name in 1838.

 It is native to Africa and southern Asia.
</item 11>

<item 12>
Caryophyllales
Caryophyllales ( ) is an order of flowering plants that includes the cacti, carnations, amaranths, ice plants, beets, and many carnivorous plants.

 Many members are succulent, having fleshy stems or leaves.
</item 12>

<item 13>
Cassiope mertensiana
Cassiope mertensiana is a species of flowering plant known by the common names western moss heather and white mountain heather.
</item 13>

<item 14>
Psychopsis
Psychopsis, abbreviated Psychp in horticultural trade, is a genus of 5 known species of orchids native to northern South America, Central America and Trinidad.

 It was formerly included in the massively paraphyletic "wastebin genus" "Oncidium".

 The genus as a whole is commonly called butterfly orchids, but some species of other orchid genera are also called thus.
</item 14>

<item 15>
Rapanea
Rapanea is a genus of plant in family Primulaceae.

 It has often been placed in synonymy with "Myrsine", and many species have been moved to "Myrsine".
</item 15>

<item 16>
Butea
Butea is a genus of flowering plants belonging to the pea family, Fabaceae.

 It is sometimes considered to have only two species, "B. monosperma" and "B. superba", or is expanded to include four or five species.
</item 16>

<item 17>
Hippeastrinae
Hippeastrinae is a subtribe of plants classified under the tribe Hippeastreae.

 It belongs to the subfamily Amaryllidoideae of the Amaryllis family (Amaryllidaceae).
</item 17>

<item 18>
Echeveria
Echeveria is a large genus of flowering plants in the Crassulaceae family, native to semi-desert areas of Central America, Mexico and northwestern South
America.
</item 18>

<item 19>
Cyrtanthus
Cyrtanthus is a genus of perennial, herbaceous and bulbous plants in the family Amaryllidaceae, subfamily Amaryllidoideae.
</item 19>

<item 20>
Deutzia
Deutzia ( or ) is a genus of about 60 species of flowering plants in the family Hydrangeaceae, native to eastern and central Asia (from the Himalayas east to
Japan and the Philippines), and Central America and also Europe.

 By far the highest species diversity is in China, where 50 species occur.
</item 20>
=== END ITEM id=def52c3e8cd19235 ===

=== ITEM id=6c093280018bff32 ===
Gold sentences and facts:
Sentence 0: Adobe Flash Player Original author ( s ) FutureWave Macromedia Developer ( s ) Adobe Systems Initial release 1996 ; 22 years ago ( 1996 ) Stable release ( s ) ( ± ) Windows , macOS , Linux , Chrome OS 28.0. 0.137 / January 9 , 2018 ; 16 days ago ( 2018 - 01 - 09 ) Android 4.0. x 11.1. 115.81 / September 10 , 2013 ; 4 years ago ( 2013 - 09 - 10 ) Android 2. x and 3. x 11.1. 111.73 / September 10 , 2013 ; 4 years ago ( 2013 - 09 - 10 ) Solaris 11.2. 202.223 / March 28 , 2012 ; 5 years ago ( 2012 - 03 - 28 ) Preview release ( s ) ( ± ) Windows , macOS , Linux , Chrome OS 28.0. 0.152 Beta / January 24 , 2018 ; 1 day ago ( 2018 - 01 - 24 ) Written in C++ Operating system Windows , macOS , Linux , Chrome OS , Solaris , BlackBerry Tablet OS , Android , and Pocket PC Platform Web browsers and ActiveX - based software Available in Chinese Simplified , Chinese Traditional , English , French , German , Italian , Japanese , Polish , Russian , Spanish , Korean , and Turkish Type Run - time environment , Media player , and Browser extension License Freeware Website www.adobe.com/products/flashplayer.html
  Fact 0.0: Adobe Flash Player's original authors were FutureWave and Macromedia.
  Fact 0.1: Adobe Flash Player's developer is Adobe Systems.
  Fact 0.2: Adobe Flash Player's initial release was in 1996.
  Fact 0.3: Adobe Flash Player stable release 28.0.0.137 for Windows, macOS, Linux, and Chrome OS was released January 9, 2018.
  Fact 0.4: Adobe Flash Player stable release 11.1.115.81 for Android 4.0.x was released September 10, 2013.
  Fact 0.5: Adobe Flash Player stable release 11.1.111.73 for Android 2.x and 3.x was released September 10, 2013.
  Fact 0.6: Adobe Flash Player stable release 11.2.202.223 for Solaris was released March 28, 2012.
  Fact 0.7: Adobe Flash Player preview release 28.0.0.152 Beta for Windows, macOS, Linux, and Chrome OS was released January 24, 2018.
  Fact 0.8: Adobe Flash Player is written in C++.
  Fact 0.9: Adobe Flash Player runs on Windows, macOS, Linux, Chrome OS, Solaris, BlackBerry Tablet OS, Android, and Pocket PC.
  Fact 0.10: Adobe Flash Player's platform is web browsers and ActiveX-based software.
  Fact 0.11: Adobe Flash Player is available in Chinese Simplified, Chinese Traditional, English, French, German, Italian, Japanese, Polish, Russian, Spanish, Korean, and Turkish.
  Fact 0.12: Adobe Flash Player's type is run-time environment, media player, and browser extension.
  Fact 0.13: Adobe Flash Player is freeware.
  Fact 0.14: Adobe Flash Player's website is www.adobe.com/products/flashplayer.html.
Sentence 1: Availability on desktop operating systems Platform Latest version Browser support Windows XP and later Windows Server 2003 and later 28.0. 0.137 Firefox , Chrome , Chromium , Safari , Opera , Internet Explorer , Microsoft Edge Windows 2000 11.1. 102.55 ? Windows 98 and ME 9.0. 115.0 ? Windows 95 and NT 4 7.0. 14.0 ? Mac OS X 10.6 or later 28.0. 0.137 Firefox , Chrome , Chromium , Safari , Opera Mac OS X 10.5 10.3. 183.90 ? Classic Mac OS , PowerPC 7.0. 14.0 ? Classic Mac OS , 68k 5.0 ? Linux 28.0. 0.137 Firefox , Chrome , Chromium , Opera Solaris 11.2. 202.223 ?
  Fact 1.0: On Windows XP and later and Windows Server 2003 and later, the latest Adobe Flash Player version is 28.0.0.137.
  Fact 1.1: On Windows XP and later and Windows Server 2003 and later, Adobe Flash Player is supported in Firefox, Chrome, Chromium, Safari, Opera, Internet Explorer, and Microsoft Edge.
  Fact 1.2: On Windows 2000, the latest Adobe Flash Player version is 11.1.102.55, marked as uncertain in the source.
  Fact 1.3: On Windows 98 and ME, the latest Adobe Flash Player version is 9.0.115.0, marked as uncertain in the source.
  Fact 1.4: On Windows 95 and NT 4, the latest Adobe Flash Player version is 7.0.14.0, marked as uncertain in the source.
  Fact 1.5: On Mac OS X 10.6 or later, the latest Adobe Flash Player version is 28.0.0.137.
  Fact 1.6: On Mac OS X 10.6 or later, Adobe Flash Player is supported in Firefox, Chrome, Chromium, Safari, and Opera.
  Fact 1.7: On Mac OS X 10.5, the latest Adobe Flash Player version is 10.3.183.90, marked as uncertain in the source.
  Fact 1.8: On Classic Mac OS for PowerPC, the latest Adobe Flash Player version is 7.0.14.0, marked as uncertain in the source.
  Fact 1.9: On Classic Mac OS for 68k, the latest Adobe Flash Player version is 5.0, marked as uncertain in the source.
  Fact 1.10: On Linux, the latest Adobe Flash Player version is 28.0.0.137.
  Fact 1.11: On Linux, Adobe Flash Player is supported in Firefox, Chrome, Chromium, and Opera.
  Fact 1.12: On Solaris, the latest Adobe Flash Player version is 11.2.202.223, marked as uncertain in the source.

Retrieved items:
<item 1>
Adobe Flash Player
181.14 , codenamed Wasabi ) ( May 12 , 2011 ) Media measurement ( video analytics for websites ; desktop only ) Acoustic Echo Cancellation ( acoustic echo
cancellation , noise suppression , voice activity detection , automatic compensation for microphone input levels ; desktop only ) Integration with browser
privacy controls for managing local storage ( ClearSiteData NPAPI ) Native control panel Auto - update notification for Mac OS X Last version for Mac OS X 10.5
and Windows 2000 ( unofficially bypassing the XP installer ) Adobe replaced Extended Support Release 10.3 by 11.7 on July 9 , 2013 . Adobe Flash Player 10.3 (
version 10.3. 181.23 ) ( June 5 , 2011 ) Adobe Flash Player 10.3 ( version 10.3. 181.26 ) ( June 14 , 2011 ) Adobe Flash Player 10.3 ( version 10.3. 181.34 ) (
June 29 , 2011 ) Adobe Flash Player 10.3 ( version 10.3.
</item 1>

<item 2>
Adobe Flash Player
152.26 , codenamed Spicy ) ( February 8 , 2011 ) Stage Video , a full hardware - accelerated video pipeline Internet Explorer 9 hardware - accelerated rendering
support Custom native mouse cursors Multiple monitor fullscreen support Enhanced subpixel rendering for text Adobe Flash Player 10.2 ( version 10.2. 152.32 ) (
February 28 , 2011 ) Adobe Flash Player 10.2 ( version 10.2. 153.1 ) ( March 21 , 2011 ) Adobe Flash Player 10.2 ( version 10.2. 159.1 ) ( April 15 , 2011 )
Adobe Flash Player 10.3 ( version 10.3.
</item 2>

<item 3>
Adobe Flash Player
Adobe Systems . November 11 , 2014 . Retrieved January 12 , 2015 . Jump up ^ `` 12 / 9 / 2014 -- Release -- Flash Player 16 '' . Adobe Systems . December 9 ,
2014 . Retrieved January 12 , 2015 . Jump up ^ `` 12 / 3 / 2015 -- Release -- Flash Player 17 '' . Adobe Systems . March 12 , 2014 . Retrieved March 13 , 2015 .
Jump up ^ `` Adobe Security Bulletin '' . Retrieved March 25 , 2017 . Further reading ( edit ) Understanding Flash Player with Adobe Scout -- an article
discussing the internals of the player and the Adobe Scout profiling tool External links ( edit ) Adobe Flash Player Flash Tester ( explains official old
working version check ) Adobe Flash File formats ActionScript ( AS ) Action Message Format ( AMF ) Flash Video ( FLV ) Flash XML Graphics ( FXG ) Local shared
objects ( LSOs ) MXML Flash Movie ( SWF ) Flash Code Library ( SWC ) Software ( list ) Players Adobe AIR Adobe Flash Player OpenFL Gnash Lightspark
</item 3>

<item 4>
Adobe Flash Player
0.11 , codenamed ( Atka ) ) ( November 16 , 2017 ) See also ( edit ) Adobe AIR Adobe Shockwave Apache Flex Microsoft Silverlight References and Notes ( edit ) ^
Jump up to : `` Adobe - Flash Player '' . Adobe.com . Adobe Systems . Retrieved 9 January 2018 . ^ Jump up to : `` Archived Flash Player versions '' . Adobe.com
. Adobe Systems . Retrieved 20 October 2015 . Jump up ^ `` Download Flash Player 28 Beta '' . labs.adobe.com . Adobe Systems . Retrieved 2018 - 01 - 25 . Jump
up ^ `` Adobe Flash Player Download '' . Adobe Systems . Retrieved August 10 , 2016 . Jump up ^ `` Why You Should Ditch Adobe Shockwave '' . Krebs on Security .
May 14 , 2014 . Retrieved February 21 , 2015 . Jump up ^ `` Adobe Flash Runtimes Statistics '' . Adobe Systems Incorporated . Retrieved January 2 , 2013 .
</item 4>

<item 5>
Adobe Flash Player
47.0 and Linux 9.0. 48.0 , codenamed Hotblack ) ( June 11 , 2007 ) Security Update Adobe Flash Player 9 Update 3 ( version 9.0. 115.0 , codenamed Moviestar or
Frogstar ) ( December 2007 ) H. 264 AAC ( HE - AAC , AAC Main Profile , and AAC - LC ) New Flash Video file format F4V based on the ISO base media file format (
MPEG - 4 Part 12 ) Support for container formats based on the ISO base media file format Last version for Windows 98 / ME and other platforms Adobe Flash Player
10 ( version 10.0. 12.36 , codenamed Astro ) ( October 15 , 2008 ) New Features 3D object transformations Custom filters via Pixel Bender Advanced text support
Speex audio codec Real Time Media Flow Protocol ( RTMFP ) Dynamic sound generation Vector data type Enhanced Features Larger bitmap support Graphics drawing API
Context menu Hardware acceleration Anti-aliasing engine ( Saffron 3.1 ) Read / write clipboard access WMODE Adobe Flash Player 10 ( version 10.0.
</item 5>

<item 6>
Adobe Flash Player
32.18 ) ( July 27 , 2009 ) Adobe Flash Player 10 ( version 10.0. 42.34 ) ( November 16 , 2009 ) Adobe Flash Player 10 ( version 10.0. 45.2 ) ( February 21 ,
2010 ) Adobe Flash Player 10.1 ( version 10.1. 53.64 , codenamed Argo ) ( June 10 , 2010 ) Reuse of bitmap data copies for better memory management Improved
garbage collector Hardware - based H. 264 video decoding HTTP Dynamic Streaming Peer - assisted networking and multicast Support for browser privacy modes
Multi-touch APIs For Macs / OSX 10.4 ppc or later Using Cocoa UI for Macs Use of double - buffered OpenGL context for fullscreen Use of Core Animation Adobe
Flash Player 10.2 ( version 10.2.
</item 6>

<item 7>
Adobe Flash Player
pkg Installation Support Adobe Flash Player 12 ( codenamed Jones ) Improved Mac . pkg Installation Support for the work flow and UI Support for Internet
Explorer 11 on Windows 7 Support for Safe Mode in Safari 6.1 and higher 64 - bit PPAPI Flash Player for Google Chrome Graphics : Buffer Usage flag for Stage3D
Adobe Flash Player 13 ( codenamed King ) Supplementary Characters Enhancement Support for Text Field Full Screen video message tweak As of 13 May 2014 this is
the Extended Support Release . Adobe Flash Player 14 ( version 14.0. 0.125 , codenamed ( Lombard Street ( San Francisco ) Lombard ) ) ( June 10 , 2014 ) Stage
3D Standard profile Adobe Flash Player 14 ( version 14.0. 0.145 ) ( July 8 , 2014 ) Adobe Flash Player 14 ( version 14.0. 0.179 ) ( August 12 , 2014 ) Adobe
Flash Player 15 ( version 15.0.
</item 7>

<item 8>
Adobe Flash Player
202.228 ) ( March 28 , 2012 ) Adobe Flash Player 11.2 ( version 11.2. 202.233 ) ( April 12 , 2012 ) Adobe Flash Player 11.2 ( version 11.2. 202.235 , codenamed
Brannan ) ( May 3 , 2012 ) The Windows version offers automatic updater options Dropped support of the browser plug - in for mobile devices ( Android ) .
Android app developers are encouraged to use Adobe Air and Android web developers should switch to HTML5 . Extended support for Flash player 11.2 on Solaris as
it is the last version to be supported . Adobe replaced Extended Support Release 11.2 on Linux with 24.0 on December 13 , 2016 . Adobe Flash Player 11.3 (
version 11.3. 300.257 ) ( June 8 , 2012 ) Adobe Flash Player 11.3 ( version 11.3. 300.262 ) ( June 21 , 2012 ) Adobe Flash Player 11.3 ( version 11.3.
</item 8>

<item 9>
Adobe Flash Player
Retrieved on March 11 , 2011 . Jump up ^ Symantec Global Internet Threat Report for 2009 , page 40 , `` In 2009 , Symantec documented 321 vulnerabilities
affecting plug - ins for Web browsers ( figure 9 ) . ActiveX technologies were affected by 134 vulnerabilities , which was the highest among the plug - in
technologies examined . Of the remaining technologies , Java SE had 84 vulnerabilities , Adobe Reader had 49 vulnerabilities , QuickTime had 27 vulnerabilities
, and Adobe Flash Player was subject to 23 vulnerabilities . The remaining four vulnerabilities affected extensions for Firefox . '' Jump up ^ `` Adobe Patches
Flash Zero - Day Exploited by Magnitude EK '' . April 7 , 2016 . Retrieved April 25 , 2016 . Jump up ^ `` Security Advisory for Adobe Flash Player '' . April 5
, 2016 . Retrieved April 25 , 2016 . Jump up ^ Update : Premium Features for Flash Player , Adobe AIR and FP Blog Jump up ^ `` Why will Premium Flash Player
Features Kill Flash ? '' . ASVGuy .
</item 9>

<item 10>
Adobe Flash Player
0.134 , codenamed Octavia ) ( March 12 , 2015 ) Control Panel improvements Installer improvements for Mac Adobe Flash Player 18 ( version 18.0. 0.160 ,
codenamed ( Presidio of San Francisco Presidio ) ) ( June 9 , 2015 ) Contains fixes for Adobe Security Bulletin APSB 15 -- 11 Adobe Flash Player 19 ( version
19.0. 0.185 , codenamed Quint ) ( September 21 , 2015 ) Adobe Flash Player 20 ( version 20.0. 0.228 , codenamed Rankin ) ( December 8 , 2015 ) Adobe Flash
Player 21 ( version 21.0. 0.182 , codenamed Sutter ) ( March 10 , 2016 ) Adobe Flash Player 22 ( version 22.0. 0.192 , codenamed Townsend ) ( June 16 , 2016 )
Adobe Flash Player 23 ( version 23.0. 0.164 , codenamed Underwood ) ( September 13 , 2016 ) Adobe Flash Player 24 ( version 24.0.
</item 10>

<item 11>
Adobe Flash Player
Adobe AIR and Adobe Flash Player Team Blog . Adobe . Retrieved February 15 , 2014 . ^ Jump up to : `` Upcoming changes to Flash Player 's extended support
release '' . Adobe . March 5 , 2014 . Retrieved December 17 , 2014 . Jump up ^ `` Upcoming changes to Flash Player 's extended support release '' . Adobe . May
15 , 2015 . Retrieved September 30 , 2015 . Jump up ^ Campbell , Chris ( August 23 , 2016 ) . `` Where can I find the `` Extended Support Release '' of Flash
Player for Windows or Macintosh ? `` . forums.adobe.com . Adobe Systems . ^ Jump up to : Adobe Flash Player Versions , Adobe.com ^ Jump up to : `` Archived
Flash Player versions '' . Adobe . Retrieved February 18 , 2014 . Jump up ^ `` Flash Player 5 '' . System 7 Today . Retrieved October 15 , 2016 .
</item 11>

<item 12>
Adobe Flash Player
0.186 , codenamed ( Van Ness Avenue Van Ness ) ) ( December 13 , 2016 ) Adobe Flash Player 24 ( version 24.0. 0.194 ) ( January 10 , 2017 ) Adobe Flash Player
25 ( version 25.0. 0.127 , codenamed Webster ) ( March 14 , 2017 ) Adobe Flash Player 25 ( version 25.0. 0.148 ) ( April 11 , 2017 ) Adobe Flash Player 25 (
version 25.0. 0.163 ) ( April 20 , 2017 ) Adobe Flash Player 26 ( version 26.0. 0.131 , codenamed York ) ( June 13 , 2017 ) Adobe Flash Player 27 ( version
27.0. 0.130 , codenamed Zoe ) ( September 12 , 2017 ) Adobe Flash Player 27 ( version 27.0. 0.159 ) ( October 10 , 2017 ) Adobe Flash Player 28 ( version 28.0.
</item 12>

<item 13>
Adobe Flash Player
Macromedia Flash Player 8 ( version 8.0. 24.0 ) ( April 23 , 2006 ) Adobe Flash Player 9 ( version 9.0. 15.0 , codenamed Zaphod and formerly named Flash Player
8.5 ) ( June 22 , 2006 ) Introduction of ActionScript Virtual Machine 2 ( AVM2 ) with AVM1 retained for compatibility ActionScript 3 ( a superset of ECMAScript
3 ) via AVM2 E4X , which is a new approach to parsing XML Support for binary sockets Support for regular expressions and namespaces AVM2 donated to Mozilla
Foundation as open - source virtual machine named Tamarin Adobe Flash Player 9 Update 1 ( version 9.0. 28.0 , codenamed Marvin ) ( November 9 , 2006 ) Support
for fullscreen mode Adobe Flash Player 9 ( version 9.0. 45.0 ) ( March 27 , 2007 ) Support for Creative Suite 3 . Adobe Flash Player 9 Update 2 ( version Mac /
Windows 9.0. 47.0 and Linux 9.0.
</item 13>

<item 14>
Adobe Flash Player
Adobe Flash Player - wikipedia Adobe Flash Player Jump to : navigation , search Adobe Flash Player Original author ( s ) FutureWave Macromedia Developer ( s )
Adobe Systems Initial release 1996 ; 22 years ago ( 1996 ) Stable release ( s ) ( ± ) Windows , macOS , Linux , Chrome OS 28.0. 0.137 / January 9 , 2018 ; 16
days ago ( 2018 - 01 - 09 ) Android 4.0. x 11.1. 115.81 / September 10 , 2013 ; 4 years ago ( 2013 - 09 - 10 ) Android 2. x and 3. x 11.1. 111.73 / September 10
, 2013 ; 4 years ago ( 2013 - 09 - 10 ) Solaris 11.2. 202.223 / March 28 , 2012 ; 5 years ago ( 2012 - 03 - 28 ) Preview release ( s ) ( ± ) Windows , macOS ,
Linux , Chrome OS 28.0.
</item 14>

<item 15>
Adobe Flash Player
183.5 ) ( August 14 , 2011 ) Adobe Flash Player 10.3 ( version 10.3. 183.7 ) ( August 24 , 2011 ) Adobe Flash Player 10.3 ( version 10.3. 183.10 ) ( September
21 , 2011 ) Adobe Flash Player 10.3 ( version 10.3. 183.11 ) ( November 11 , 2011 ) Adobe Flash Player 10.3 ( version 10.3. 183.25 ) ( September 18 , 2012 )
Adobe Flash Player 10.3 ( version 10.3. 183.29 ) ( October 8 , 2012 ) Adobe Flash Player 11 ( version 11.0. 1.152 , codenamed Serrano ) ( October 4 , 2011 )
Desktop only Stage 3D accelerated graphics rendering Desktop : Windows ( DirectX 9 ) , OS X ( Intel processor only ) and Linux ( OpenGL 1.3 ) , SwiftShader
fallback Mobile : Android and iOS ( OpenGL ES 2 ) H.
</item 15>

<item 16>
Adobe Flash Player
0.152 , codenamed ( Market Street ( San Francisco ) Market ) ) ( September 9 , 2014 ) Improved support for browser zoom levels Adobe Flash Player 15 ( version
15.0. 0.167 ) ( September 24 , 2014 ) Adobe Flash Player 15 ( version 15.0. 0.223 ) ( November 11 , 2014 ) Adobe Flash Player 15 ( version 15.0. 0.239 ) (
November 25 , 2014 ) Adobe Flash Player 16 ( version 16.0. 0.235 , codenamed Natoma ) ( December 12 , 2014 ) Stage3D -- Standard Constrained Profile PPAPI
Installers for Windows and Mac Adobe Flash Player 16 ( version 16.0. 0.257 ) ( January 13 , 2015 ) Adobe Flash Player 16 ( version 16.0. 0.287 ) ( January 22 ,
2015 ) Adobe Flash Player 17 ( version 17.0.
</item 16>

<item 17>
Adobe Flash Player
0.137 Firefox , Chrome , Chromium , Safari , Opera , Internet Explorer , Microsoft Edge Windows 2000 11.1. 102.55 ? Windows 98 and ME 9.0. 115.0 ? Windows 95
and NT 4 7.0. 14.0 ? Mac OS X 10.6 or later 28.0. 0.137 Firefox , Chrome , Chromium , Safari , Opera Mac OS X 10.5 10.3. 183.90 ? Classic Mac OS , PowerPC 7.0.
14.0 ? Classic Mac OS , 68k 5.0 ? Linux 28.0. 0.137 Firefox , Chrome , Chromium , Opera Solaris 11.2. 202.223 ? Mobile platforms ( edit ) Main article : Adobe
Integrated Runtime In 2011 , Flash Player had emerged as the de facto standard for online video publishing on the desktop , with adaptive bitrate video
streaming , DRM , and fullscreen support .
</item 17>

<item 18>
Adobe Flash Player
adobe.com . Retrieved May 18 , 2012 . ^ Jump up to : `` Flash Player and Adobe AIR feature list '' . adobe.com . Retrieved May 9 , 2013 . Jump up ^ `` Flash
Player 12.0. 0.3 '' . Adobe Systems . November 14 , 2013 . Retrieved December 22 , 2013 . Jump up ^ `` Adobe Labs Downloads '' . Adobe . April 22 , 2015 .
Retrieved April 25 , 2015 . Jump up ^ `` Flash Player 13.0. 0.80 '' . Adobe Systems . January 28 , 2014 . Retrieved February 18 , 2014 . Jump up ^ `` 8 / 12 /
2014 -- Release -- Flash Player 14 '' . Adobe Systems . August 12 , 2014 . Retrieved January 12 , 2015 . Jump up ^ `` 11 / 11 / 2014 -- Release -- Flash Player
15 '' . Adobe Systems . November 11 , 2014 .
</item 18>

<item 19>
Adobe Flash Player
0.152 Beta / January 24 , 2018 ; 1 day ago ( 2018 - 01 - 24 ) Written in C++ Operating system Windows , macOS , Linux , Chrome OS , Solaris , BlackBerry Tablet
OS , Android , and Pocket PC Platform Web browsers and ActiveX - based software Available in Chinese Simplified , Chinese Traditional , English , French ,
German , Italian , Japanese , Polish , Russian , Spanish , Korean , and Turkish Type Run - time environment , Media player , and Browser extension License
Freeware Website www.adobe.com/products/flashplayer.html Adobe Flash Player ( labeled Shockwave Flash in Internet Explorer and Firefox ) is freeware software
for using content created on the Adobe Flash platform , including viewing multimedia , executing rich Internet applications , and streaming video and audio .
Flash Player can run from a web browser as a browser plug - in or on supported mobile devices . Flash Player was created by Macromedia and has been developed
and distributed by Adobe Systems since Adobe acquired Macromedia . Flash Player runs SWF files that can be created by the Adobe Animate and Adobe Flash
Professional authoring tools , by Adobe Flash Builder or by third party tools such as FlashDevelop .
</item 19>

<item 20>
Adobe Flash Player
264 / AVC software encoding for cameras Native 64 - bit Asynchronous bitmap decoding TLS secure sockets Desktop and mobile Stage Video hardware acceleration
Native extension libraries Desktop : Windows (. dll ) , OS X (. framework ) Mobile : Android (. jar , . so ) , iOS (. a ) JPEG XR decoding G. 711 audio
compression for telephony Protected HTTP Dynamic Streaming ( HDS ) Unlimited bitmap size LZMA SWF compression Mobile only H. 264 / AAC playback Front - facing
camera Background audio playback Device speaker control 16 - and 32 - bit color depth Adobe Flash Player 11.1 ( version 11.1. 102.55 , codenamed Anza ) (
November 10 , 2011 ) Last version of the web browser plug - in for mobile devices ( made for Android 2.2 to 4.0. 3 ) iOS 5 native extensions for AIR StageText :
Native text input UI for Android Security enhancements , last official version for Windows 2000 Adobe Flash Player 11.1 ( version 11.1. 102.62 ) ( March 5 ,
2012 ) Adobe Flash Player 11.2 ( version 11.2.
</item 20>
=== END ITEM id=6c093280018bff32 ===

=== ITEM id=a5fef5a8d910ce6d ===
Gold sentences and facts:
Sentence 0: Mac OS X , OS X , and macOS version information Version Codename Darwin version Processor support Application support Kernel Date announced Release date Most recent version Rhapsody Developer Release Grail1Z4 / Titan1U 32 - bit PowerPC 32 - bit PowerPC 32 - bit Unknown August 31 , 1997 DR2 ( May 14 , 1998 ) Mac OS X Server 1.0 Hera Unknown March 16 , 1999 1.2 v3 ( October 27 , 2000 ) Mac OS X Developer Preview Unknown May 11 , 1998 March 16 , 1999 DP4 ( April 5 , 2000 ) Mac OS X Public Beta Kodiak 1.2. 1 Unknown September 13 , 2000 N / A Mac OS X 10.0 Cheetah 1.3. 1 Unknown March 24 , 2001 10.0. 4 ( June 22 , 2001 ) Mac OS X 10.1 Puma 1.4. 1 / 5 July 18 , 2001 September 25 , 2001 10.1. 5 ( June 6 , 2002 ) Mac OS X 10.2 Jaguar 6 32 / 64 - bit PowerPC May 6 , 2002 August 24 , 2002 10.2. 8 ( October 3 , 2003 ) Mac OS X 10.3 Panther 7 32 / 64 - bit PowerPC June 23 , 2003 October 24 , 2003 10.3. 9 ( April 15 , 2005 ) Mac OS X 10.4 Tiger 8 32 / 64 - bit PowerPC and Intel 32 / 64 - bit PowerPC and Intel May 4 , 2004 April 29 , 2005 10.4. 11 ( November 14 , 2007 ) Mac OS X 10.5 Leopard 9 32 / 64 - bit PowerPC and Intel June 26 , 2006 October 26 , 2007 10.5. 8 ( August 5 , 2009 ) Mac OS X 10.6 Snow Leopard 10 32 / 64 - bit Intel 32 / 64 - bit Intel 32 - bit PowerPC 32 / 64 - bit June 9 , 2008 August 28 , 2009 10.6. 8 v1. 1 ( July 25 , 2011 ) Mac OS X 10.7 Lion 11 64 - bit Intel 32 / 64 - bit Intel October 20 , 2010 July 20 , 2011 10.7. 5 ( September 19 , 2012 ) OS X 10.8 Mountain Lion 12 64 - bit February 16 , 2012 July 25 , 2012 10.8. 5 ( 12F45 ) ( October 3 , 2013 ) OS X 10.9 Mavericks 13 June 10 , 2013 October 22 , 2013 10.9. 5 ( 13F1112 ) ( September 18 , 2014 ) OS X 10.10 Yosemite 14 June 2 , 2014 October 16 , 2014 10.10. 5 ( 14F27 ) ( August 13 , 2015 ) OS X 10.11 El Capitan 15 June 8 , 2015 September 30 , 2015 10.11. 6 ( 15G31 ) ( July 18 , 2016 ) macOS 10.12 Sierra 16 June 13 , 2016 September 20 , 2016 10.12. 6 ( 16G29 ) ( July 19 , 2017 ) macOS 10.13 High Sierra 17 June 5 , 2017 September 25 , 2017 10.13. 4 ( 17E199 ) ( March 29 , 2018 )
  Fact 0.0: Rhapsody Developer Release had the codenames Grail1Z4 and Titan1U
  Fact 0.1: Rhapsody Developer Release supported 32-bit PowerPC processors
  Fact 0.2: Rhapsody Developer Release applications were 32-bit PowerPC
  Fact 0.3: Rhapsody Developer Release was announced August 31, 1997
  Fact 0.4: The most recent Rhapsody Developer Release version is DR2 (May 14, 1998)
  Fact 0.5: Mac OS X Server 1.0 had the codename Hera
  Fact 0.6: Mac OS X Server 1.0 was released March 16, 1999
  Fact 0.7: The most recent Mac OS X Server 1.0 version is 1.2v3 (October 27, 2000)
  Fact 0.8: Mac OS X Developer Preview was announced May 11, 1998
  Fact 0.9: The most recent Mac OS X Developer Preview version is DP4 (April 5, 2000)
  Fact 0.10: Mac OS X Public Beta had the codename Kodiak
  Fact 0.11: Mac OS X Public Beta had Darwin version 1.2.1
  Fact 0.12: Mac OS X Public Beta was released September 13, 2000
  Fact 0.13: Mac OS X Public Beta has no most recent version listed (N/A)
  Fact 0.14: Mac OS X 10.0 had the codename Cheetah
  Fact 0.15: Mac OS X 10.0 had Darwin version 1.3.1
  Fact 0.16: Mac OS X 10.0 was released March 24, 2001
  Fact 0.17: The most recent Mac OS X 10.0 version is 10.0.4 (June 22, 2001)
  Fact 0.18: Mac OS X 10.1 had the codename Puma
  Fact 0.19: Mac OS X 10.1 had Darwin version 1.4.1 / 5
  Fact 0.20: Mac OS X 10.1 was announced July 18, 2001
  Fact 0.21: Mac OS X 10.1 was released September 25, 2001
  Fact 0.22: The most recent Mac OS X 10.1 version is 10.1.5 (June 6, 2002)
  Fact 0.23: Mac OS X 10.2 had the codename Jaguar
  Fact 0.24: Mac OS X 10.2 had Darwin version 6
  Fact 0.25: Mac OS X 10.2 supported 32-bit and 64-bit PowerPC processors
  Fact 0.26: Mac OS X 10.2 was announced May 6, 2002
  Fact 0.27: Mac OS X 10.2 was released August 24, 2002
  Fact 0.28: The most recent Mac OS X 10.2 version is 10.2.8 (October 3, 2003)
  Fact 0.29: Mac OS X 10.3 had the codename Panther
  Fact 0.30: Mac OS X 10.3 had Darwin version 7
  Fact 0.31: Mac OS X 10.3 supported 32-bit and 64-bit PowerPC processors
  Fact 0.32: Mac OS X 10.3 was announced June 23, 2003
  Fact 0.33: Mac OS X 10.3 was released October 24, 2003
  Fact 0.34: The most recent Mac OS X 10.3 version is 10.3.9 (April 15, 2005)
  Fact 0.35: Mac OS X 10.4 had the codename Tiger
  Fact 0.36: Mac OS X 10.4 had Darwin version 8
  Fact 0.37: Mac OS X 10.4 supported 32-bit and 64-bit PowerPC and Intel processors
  Fact 0.38: Mac OS X 10.4 was announced May 4, 2004
  Fact 0.39: Mac OS X 10.4 was released April 29, 2005
  Fact 0.40: The most recent Mac OS X 10.4 version is 10.4.11 (November 14, 2007)
  Fact 0.41: Mac OS X 10.5 had the codename Leopard
  Fact 0.42: Mac OS X 10.5 had Darwin version 9
  Fact 0.43: Mac OS X 10.5 supported 32-bit and 64-bit PowerPC and Intel processors
  Fact 0.44: Mac OS X 10.5 was announced June 26, 2006
  Fact 0.45: Mac OS X 10.5 was released October 26, 2007
  Fact 0.46: The most recent Mac OS X 10.5 version is 10.5.8 (August 5, 2009)
  Fact 0.47: Mac OS X 10.6 had the codename Snow Leopard
  Fact 0.48: Mac OS X 10.6 had Darwin version 10
  Fact 0.49: Mac OS X 10.6 supported 32-bit and 64-bit Intel processors
  Fact 0.50: Mac OS X 10.6 supported 32-bit PowerPC processors
  Fact 0.51: Mac OS X 10.6 was announced June 9, 2008
  Fact 0.52: Mac OS X 10.6 was released August 28, 2009
  Fact 0.53: The most recent Mac OS X 10.6 version is 10.6.8 v1.1 (July 25, 2011)
  Fact 0.54: Mac OS X 10.7 had the codename Lion
  Fact 0.55: Mac OS X 10.7 had Darwin version 11
  Fact 0.56: Mac OS X 10.7 supported 64-bit Intel processors
  Fact 0.57: Mac OS X 10.7 was announced October 20, 2010
  Fact 0.58: Mac OS X 10.7 was released July 20, 2011
  Fact 0.59: The most recent Mac OS X 10.7 version is 10.7.5 (September 19, 2012)
  Fact 0.60: OS X 10.8 had the codename Mountain Lion
  Fact 0.61: OS X 10.8 had Darwin version 12
  Fact 0.62: OS X 10.8 supported 64-bit Intel processors
  Fact 0.63: OS X 10.8 was announced February 16, 2012
  Fact 0.64: OS X 10.8 was released July 25, 2012
  Fact 0.65: The most recent OS X 10.8 version is 10.8.5 (12F45) (October 3, 2013)
  Fact 0.66: OS X 10.9 had the codename Mavericks
  Fact 0.67: OS X 10.9 had Darwin version 13
  Fact 0.68: OS X 10.9 was announced June 10, 2013
  Fact 0.69: OS X 10.9 was released October 22, 2013
  Fact 0.70: The most recent OS X 10.9 version is 10.9.5 (13F1112) (September 18, 2014)
  Fact 0.71: OS X 10.10 had the codename Yosemite
  Fact 0.72: OS X 10.10 had Darwin version 14
  Fact 0.73: OS X 10.10 was announced June 2, 2014
  Fact 0.74: OS X 10.10 was released October 16, 2014
  Fact 0.75: The most recent OS X 10.10 version is 10.10.5 (14F27) (August 13, 2015)
  Fact 0.76: OS X 10.11 had the codename El Capitan
  Fact 0.77: OS X 10.11 had Darwin version 15
  Fact 0.78: OS X 10.11 was announced June 8, 2015
  Fact 0.79: OS X 10.11 was released September 30, 2015
  Fact 0.80: The most recent OS X 10.11 version is 10.11.6 (15G31) (July 18, 2016)
  Fact 0.81: macOS 10.12 had the codename Sierra
  Fact 0.82: macOS 10.12 had Darwin version 16
  Fact 0.83: macOS 10.12 was announced June 13, 2016
  Fact 0.84: macOS 10.12 was released September 20, 2016
  Fact 0.85: The most recent macOS 10.12 version is 10.12.6 (16G29) (July 19, 2017)
  Fact 0.86: macOS 10.13 had the codename High Sierra
  Fact 0.87: macOS 10.13 had Darwin version 17
  Fact 0.88: macOS 10.13 was announced June 5, 2017
  Fact 0.89: macOS 10.13 was released September 25, 2017
  Fact 0.90: The most recent macOS 10.13 version is 10.13.4 (17E199) (March 29, 2018)
Sentence 1: macOS Screenshot of the macOS High Sierra desktop Developer Apple , Inc . Written in C++ Objective - C Swift OS family Macintosh , Unix Working state Current Source model Closed source ( with open source components ) Initial release March 24 , 2001 ; 17 years ago ( 2001 - 03 - 24 ) Latest release 10.13. 4 ( 17E202 ) ( April 24 , 2018 ; 2 days ago ( 2018 - 04 - 24 ) ) ( ± ) Latest preview 10.13. 5 beta 2 ( 17B45c ) ( April 17 , 2018 ; 9 days ago ( 2018 - 04 - 17 ) ) ( ± ) Marketing target Personal computing Available in 34 languages List of languages As of macOS Sierra : Arabic , Catalan , Croatian , Chinese ( Simplified ) , Chinese ( Traditional ) , Czech , Danish , Dutch , English , Finnish , French , German , Greek , Hebrew , Hungarian , Indonesian , Italian , Japanese , Korean , Malay , Norwegian , Polish , Portuguese ( Brazil ) , Portuguese ( Portugal ) , Romanian , Russian , Slovak , Spanish ( Mexico ) , Spanish ( Spain ) , Swedish , Thai , Turkish , Ukrainian , Vietnamese Update method Mac App Store ( 10.8 + ) Software Update ( 10.0 -- 10.7 ) Platforms x86 - 64 ( 10.4. 7 - present ) IA - 32 ( 10.4. 4 -- 10.6. 8 ; discontinued ) PowerPC ( 10.0 -- 10.5. 8 ; discontinued ) Kernel type Hybrid ( XNU ) Default user interface Graphical ( Aqua ) License Commercial software , proprietary software Preceded by Classic Mac OS Official website www.apple.com/macos Support status Supported
  Fact 1.0: macOS infobox: developer is Apple Inc.
  Fact 1.1: macOS is written in C++, Objective-C, and Swift
  Fact 1.2: macOS belongs to the Macintosh and Unix OS family
  Fact 1.3: macOS is a current working system
  Fact 1.4: macOS is closed source, with open source components
  Fact 1.5: macOS initial release was March 24, 2001
  Fact 1.6: Latest macOS release is 10.13.4 (17E202), April 24, 2018
  Fact 1.7: Latest macOS preview is 10.13.5 beta 2 (17B45c), April 17, 2018
  Fact 1.8: macOS marketing target is personal computing
  Fact 1.9: As of macOS Sierra, macOS is available in 34 languages: Arabic, Catalan, Croatian, Chinese (Simplified), Chinese (Traditional), Czech, Danish, Dutch, English, Finnish, French, German, Greek, Hebrew, Hungarian, Indonesian, Italian, Japanese, Korean, Malay, Norwegian, Polish, Portuguese (Brazil), Portuguese (Portugal), Romanian, Russian, Slovak, Spanish (Mexico), Spanish (Spain), Swedish, Thai, Turkish, Ukrainian, and Vietnamese
  Fact 1.10: macOS is updated through the Mac App Store for 10.8 and later
  Fact 1.11: macOS 10.0 to 10.7 were updated through Software Update
  Fact 1.12: macOS runs on x86-64 from 10.4.7 to present
  Fact 1.13: macOS ran on IA-32 from 10.4.4 to 10.6.8, now discontinued
  Fact 1.14: macOS ran on PowerPC from 10.0 to 10.5.8, now discontinued
  Fact 1.15: macOS kernel type is hybrid (XNU)
  Fact 1.16: macOS default user interface is graphical (Aqua)
  Fact 1.17: macOS license is commercial and proprietary software
  Fact 1.18: macOS is preceded by Classic Mac OS
  Fact 1.19: macOS official website is www.apple.com/macos
  Fact 1.20: macOS support status is supported
Sentence 2: macOS is the second major series of Macintosh operating systems . The first is colloquially called the `` classic '' Mac OS , which was introduced in 1984 , and the final release of which was Mac OS 9 in 1999 . The first desktop version , Mac OS X 10.0 , was released in March 2001 , with its first update , 10.1 , arriving later that year . After this , Apple began naming its releases after big cats , which lasted until OS X 10.8 Mountain Lion . Since OS X 10.9 Mavericks , releases have been named after landmarks in California . Apple shortened the name to `` OS X '' in 2012 and then changed it to `` macOS '' in 2016 , adopting the nomenclature that it uses for their other operating systems , iOS , watchOS , and tvOS . The latest version is macOS High Sierra , which was publicly released in September 2017 .
  Fact 2.0: macOS is the second major series of Macintosh operating systems
  Fact 2.1: The first series is colloquially called the classic Mac OS
  Fact 2.2: Classic Mac OS was introduced in 1984
  Fact 2.3: The final classic Mac OS release was Mac OS 9 in 1999
  Fact 2.4: The first desktop version of macOS was Mac OS X 10.0, released in March 2001
  Fact 2.5: Mac OS X 10.1 was the first update, arriving later in 2001
  Fact 2.6: After this, Apple named its releases after big cats, until OS X 10.8 Mountain Lion
  Fact 2.7: Since OS X 10.9 Mavericks, releases have been named after landmarks in California
  Fact 2.8: Apple shortened the name to OS X in 2012
  Fact 2.9: Apple changed the name to macOS in 2016
  Fact 2.10: The name change adopted the nomenclature Apple uses for iOS, watchOS, and tvOS
  Fact 2.11: The latest version is macOS High Sierra
  Fact 2.12: macOS High Sierra was publicly released in September 2017

Retrieved items:
<item 1>
macOS
With increasing popularity of the internet , Apple offered additional online services , including the . Mac , MobileMe and most recently iCloud products . It
later began selling third - party applications through the Mac App Store . Newer versions of Mac OS X also included modifications to the general interface ,
moving away from the striped gloss and transparency of the initial versions . Some applications began to use a brushed metal appearance , or non-pinstriped
titlebar appearance in version 10.4 . In Leopard , Apple announced a unification of the interface , with a standardized gray - gradient window style . In 2006 ,
the first Intel Macs released used a specialized version of Mac OS X 10.4 Tiger . A key development for the system was the announcement and release of the
iPhone from 2007 onwards . While Apple 's previous iPod media players used a minimal operating system , the iPhone used an operating system based on Mac OS X ,
which would later be called `` iPhone OS '' and then iOS . The simultaneous release of two operating systems based on the same frameworks placed tension on
Apple , which cited the iPhone as forcing it to delay Mac OS X 10.5 Leopard .
</item 1>

<item 2>
macOS
Left to right : Cheetah / Puma ( 1 ) , Jaguar ( 2 ) , Panther ( 3 ) , Tiger ( 4 ) , Leopard ( 5 ) , Snow Leopard ( 6 ) , Lion ( 7 ) , Mountain Lion ( 8 ) ,
Mavericks ( 9 ) , Yosemite ( 10 ) , El Capitan ( 11 ) , Sierra ( 12 ) High Sierra ( 13 ) . Mac OS X , OS X , and macOS version information Version Codename
Darwin version Processor support Application support Kernel Date announced Release date Most recent version Rhapsody Developer Release Grail1Z4 / Titan1U 32 -
bit PowerPC 32 - bit PowerPC 32 - bit Unknown August 31 , 1997 DR2 ( May 14 , 1998 ) Mac OS X Server 1.0 Hera Unknown March 16 , 1999 1.2 v3 ( October 27 , 2000
) Mac OS X Developer Preview Unknown May 11 , 1998 March 16 , 1999 DP4 ( April 5 , 2000 ) Mac OS X Public Beta Kodiak 1.2.
</item 2>

<item 3>
Mac OS X, developed after a major overhaul begun in 1996, launched with the 2000 Public Beta and 2001’s slow, feature-limited Cheetah; Puma improved
performance. Jaguar and Panther added major interface and application advances, while Tiger introduced Spotlight and other features. Later releases added 64-bit
technologies, Intel support, iOS-inspired features, and annual updates. Apple’s big-cat naming shifted to California locations with Mavericks; Yosemite brought
a flatter design. “X
</item 3>

<item 4>
macOS
12 OS X 10.10 Yosemite 4.13 OS X 10.11 El Capitan 4.14 macOS 10.12 Sierra 4.15 macOS 10.13 High Sierra 5 Reception 5.1 Usage share 5.2 Malware and spyware 5.3
Promotion 6 See also 7 References 8 External links History Development Simplified history of Unix - like operating systems Main article : History of macOS The
heritage of what would become macOS had originated at NeXT , a company founded by Steve Jobs following his departure from Apple in 1985 . There , the Unix -
like NeXTSTEP operating system was developed , and then launched in 1989 . The kernel of NeXTSTEP is based upon the Mach kernel , which was originally developed
at Carnegie Mellon University , with additional kernel layers and low - level user space code derived from parts of BSD . Its graphical user interface was built
on top of an object - oriented GUI toolkit using the Objective - C programming language .
</item 4>

<item 5>
macOS
0 ) Puma ( 10.1 ) Jaguar ( 10.2 ) Panther ( 10.3 ) Tiger ( 10.4 ) Leopard ( 10.5 ) Snow Leopard ( 10.6 ) Lion ( 10.7 ) Mountain Lion ( 10.8 ) Mavericks ( 10.9 )
Yosemite ( 10.10 ) El Capitan ( 10.11 ) Sierra ( 10.12 ) High Sierra ( 10.13 ) Applications ( show ) Automator Calculator Calendar Chess Contacts Dashboard
Dictionary DVD Player FaceTime Finder Grapher iTunes ( version history ) Mac App Store Mail Messages Photo Booth Preview QuickTime Safari ( version history )
Stickies TextEdit Utilities ( show ) Activity Monitor AirPort Utility Archive Utility Audio MIDI Setup Bluetooth File Exchange ColorSync Console Crash Reporter
DigitalColor Meter Directory Utility DiskImageMounter Disk Utility Font Book Grab Help Viewer Image Capture Installer Keychain Access Migration Assistant
Network Utility ODBC Administrator Remote Install Mac OS X Screen Sharing System Preferences System Information Terminal Universal Access VoiceOver Related (
show ) Classic Mac OS Copland NeXTSTEP Rhapsody Darwin Contents ( hide ) 1 History 1.1 Development 1.2 Mac OS X 1.2.
</item 5>

<item 6>
macOS
After this , Apple began naming its releases after big cats , which lasted until OS X 10.8 Mountain Lion . Since OS X 10.9 Mavericks , releases have been named
after landmarks in California . Apple shortened the name to `` OS X '' in 2012 and then changed it to `` macOS '' in 2016 , adopting the nomenclature that it
uses for their other operating systems , iOS , watchOS , and tvOS . The latest version is macOS High Sierra , which was publicly released in September 2017 .
Between 1999 and 2009 , Apple sold a separate series of operating systems called Mac OS X Server . The initial version , Mac OS X Server 1.0 , was released in
1999 with a user interface similar to Mac OS 8.5 . After this , new versions were introduced concurrently with the desktop version of Mac OS X . Beginning with
Mac OS X 10.7 Lion , the server functions were made available as a separate package on the Mac App Store . macOS is based on technologies developed between 1985
and 1997 at NeXT , a company that Apple co-founder Steve Jobs created after leaving the company .
</item 6>

<item 7>
The list covers Mac OS X/macOS releases from 10.0 Cheetah (2001) through OS X 10.8 Mountain Lion (2012). It gives release and update dates, version numbers, and
processor support: early versions used PowerPC; Tiger supported PowerPC and Intel; Snow Leopard and Lion focused on Intel. Listed latest updates include 10.0.4
(2001), 10.1.5 (2002), 10.2.8 (
</item 7>

<item 8>
macOS
Apple has released this family of software as a free and open source operating system named Darwin . On top of Darwin , Apple layered a number of components ,
including the Aqua interface and the Finder , to complete the GUI - based operating system which is macOS . With its original introduction as Mac OS X , the
system brought a number of new capabilities to provide a more stable and reliable platform than its predecessor , the classic Mac OS . For example , pre-emptive
multitasking and memory protection improved the system 's ability to run multiple applications simultaneously without them interrupting or corrupting each other
. Many aspects of macOS 's architecture are derived from OPENSTEP , which was designed to be portable , to ease the transition from one platform to another .
For example , NeXTSTEP was ported from the original 68k - based NeXT workstations to x86 and other architectures before NeXT was purchased by Apple , and
OPENSTEP was later ported to the PowerPC architecture as part of the Rhapsody project . Prior to macOS High Sierra , and on drives other than solid state drives
( SSDs ) , the default file system is HFS+ , which it inherited from the classic Mac OS .
</item 8>

<item 9>
macOS versions progressed from Cheetah/Puma through Jaguar, Panther, Tiger, Leopard, Snow Leopard, Lion, Mountain Lion, Mavericks, Yosemite, El Capitan, Sierra,
and High Sierra. Apple used big-cat names through 10.8, then California place names beginning with Mavericks; Jaguar popularized public use of codenames. Tiger
supported 64-bit command-line, not GUI, apps; Rosetta enabled Intel Macs to run 32-bit PowerPC apps. Early releases included
</item 9>

<item 10>
macOS
Throughout the early 1990s , Apple had tried to create a `` next - generation '' OS to succeed its classic Mac OS through the Taligent , Copland and Gershwin
projects , but all of them were eventually abandoned . This led Apple to purchase NeXT in 1996 , allowing NeXTSTEP , then called OPENSTEP , to serve as the
basis for Apple 's next generation operating system . This purchase also led to Steve Jobs returning to Apple as an interim , and then the permanent CEO ,
shepherding the transformation of the programmer - friendly OPENSTEP into a system that would be adopted by Apple 's primary market of home users and creative
professionals . The project was first code named `` Rhapsody '' and then officially named Mac OS X . Mac OS X Launch of Mac OS X Mac OS X was originally
presented as the tenth major version of Apple 's operating system for Macintosh computers ; current versions of macOS retain the major version number `` 10 '' .
Previous Macintosh operating systems ( versions of the classic Mac OS ) were named using Arabic numerals , as with Mac OS 8 and Mac OS 9 .
</item 10>

<item 11>
macOS
. Apple . July 15 , 2004 . Retrieved December 20 , 2006 . The current version of Mac OS is Mac OS X ( pronounced `` Mac O-S ten '' ) . Jump up ^ Siracusa , John
( March 24 , 2006 ) . `` Five years of Mac OS X '' . Ars Technica . Condé Nast Digital . Retrieved April 15 , 2009 . Even Steve Jobs still says `` ecks ''
instead of `` ten '' sometimes . Jump up ^ Kelly , Spencer ( February 26 , 2011 ) . Click - BBC TV programme . BBC . Retrieved March 20 , 2011 . Of course X /
ɛks / does mean 10 , but anyone who used to poke around on Unix systems will know that in those days anything Unix had an X ( ˈɛks ) in it , and OS Ten is
written OS X ( ˈɛks ) in honour of the fact that it is based on UNIX , unlike its predecessors .
</item 11>

<item 12>
macOS
MacOS - Wikipedia MacOS Jump to : navigation , search This article is about the current Apple operating system for Mac computers . For pre-2001 versions , see
Classic Mac OS . `` OSX '' and `` OS X '' redirect here . For other uses , see OSX ( disambiguation ) . macOS Screenshot of the macOS High Sierra desktop
Developer Apple , Inc . Written in C++ Objective - C Swift OS family Macintosh , Unix Working state Current Source model Closed source ( with open source
components ) Initial release March 24 , 2001 ; 17 years ago ( 2001 - 03 - 24 ) Latest release 10.13. 4 ( 17E202 ) ( April 24 , 2018 ; 2 days ago ( 2018 - 04 -
24 ) ) ( ± ) Latest preview 10.13.
</item 12>

<item 13>
macOS, formerly Mac OS X and OS X, is Apple’s proprietary graphical operating system for Mac computers, developed since 2001. It uses the hybrid XNU kernel and
Aqua interface. Its first release, Mac OS X 10.0, launched in March 2001, followed by 10.1 later that year. It succeeded classic Mac OS, whose final version was
Mac OS 9 (1999). macOS is the world’s second-most-used desktop operating system; early versions
</item 13>

<item 14>
macOS
Retrieved April 15 , 2009 . The developers of the Macintosh OS at Apple have always been in this camp ( i.e. not trying to be backwards compatible no matter
what ) . It 's why so few applications from the early days of the Macintosh still work ... Jump up ^ Siracusa , John . `` OS X Panther review '' . Ars Technica
. Retrieved 30 November 2015 . Jump up ^ Gregg Keizer ( January 29 , 2007 ) . `` Microsoft 's Vista Had Major Mac Envy , Company E-Mails Reveal '' . Information
Week . Archived from the original on April 20 , 2013 . Retrieved February 28 , 2013 . Jump up ^ Orlowski , Andrew . `` The Jagwyre Review '' . The Register .
Retrieved 19 September 2017 . Using Mac OS X is like touring a land of fabulous ancient treasures - with a tourist authority that 's still busy renovating them
, and that has n't quite completed the infrastructure .
</item 14>

<item 15>
macOS, Apple’s mostly proprietary Unix-based Mac operating system, launched in 2001, succeeding classic Mac OS. Built on NeXTSTEP/OPENSTEP and the
POSIX-compliant Darwin/XNU foundation, it combines Aqua and Finder with frameworks such as Cocoa. Its evolution brought Swift, Retina support, security and
productivity features, and tighter iOS integration. HFS+ was replaced by APFS on SSDs in High Sierra (2017). Malware incidents, especially the 2011 Mac
</item 15>

<item 16>
macOS
That year , Apple removed the head of OS X development , Scott Forstall , and design was changed towards a more minimal direction . Apple 's new user interface
design , using deep color saturation , text - only buttons and a minimal , ' flat ' interface , was debuted with iOS 7 in 2013 . With OS X engineers reportedly
working on iOS 7 , the version released in 2013 , OS X 10.9 Mavericks , was something of a transitional release , with some of the skeuomorphic design removed ,
while most of the general interface of Mavericks remained unchanged . The next version , OS X 10.10 Yosemite , adopted a design similar to iOS 7 but with
greater complexity suitable for an interface controlled with a mouse . From 2012 onwards , the system has shifted to an annual release schedule similar to that
of iOS . It also steadily cut the cost of updates from Snow Leopard onwards , before removing upgrade fees altogether from 2013 onwards . Some journalists and
third - party software developers have suggested that this decision , while allowing more rapid feature release , meant less opportunity to focus on stability ,
with no version of OS X recommendable for users requiring stability and performance above new features .
</item 16>

<item 17>
macOS
8 ; discontinued ) PowerPC ( 10.0 -- 10.5. 8 ; discontinued ) Kernel type Hybrid ( XNU ) Default user interface Graphical ( Aqua ) License Commercial software ,
proprietary software Preceded by Classic Mac OS Official website www.apple.com/macos Support status Supported macOS ( / ˌmækoʊˈɛs / ; previously Mac OS X , then
OS X ) is a series of graphical operating systems developed and marketed by Apple Inc. since 2001 . It is the primary operating system for Apple 's Mac family
of computers . Within the market of desktop , laptop and home computers , and by web usage , it is the second most widely used desktop OS , after Microsoft
Windows . macOS is the second major series of Macintosh operating systems . The first is colloquially called the `` classic '' Mac OS , which was introduced in
1984 , and the final release of which was Mac OS 9 in 1999 . The first desktop version , Mac OS X 10.0 , was released in March 2001 , with its first update ,
10.1 , arriving later that year .
</item 17>

<item 18>
The references cover Apple’s OS X releases: Yosemite (2014), El Capitan (2015), and macOS Sierra (2016). They also cite U.S. trademark filings, a court ruling
favoring Apple in a dispute over the “Tiger” trademark, coverage of the Mac OS X beta and its expiration, and sources on Mac OS X 10.0 and the possible internal
use of “Cheetah” as its name.
</item 18>

<item 19>
macOS is Apple’s current Unix-based operating system for Mac computers, succeeding the classic Mac OS era. Developed by Apple, it launched on March 24, 2001,
and is mostly closed-source, with open-source components. It is written in C++, Objective-C, and Swift. As of April 2018, the latest release was macOS High
Sierra 10.13.4.
</item 19>

<item 20>
macOS
January 21 , 2009 . Retrieved January 29 , 2009 . Jump up ^ `` XProtect Explained : How Your Mac 's Built - in Anti-malware Software Works '' . How - To Geek .
May 18 , 2015 . Jump up ^ Nudd , Tim . `` Apple 's Get a Mac campaign '' . AdWeek . Retrieved 2 December 2015 . Jump up ^ Arthur , Charles . `` Apple tweaks
Microsoft over Vista ad spending '' . The Guardian . Retrieved 2 December 2015 . External links macOS -- official site macOS History Architecture Components
Technologies Server Software Versions Server 1.0 Hera Public Beta Kodiak 10.0 Cheetah 10.1 Puma 10.2 Jaguar 10.3 Panther 10.4 Tiger 10.5 Leopard 10.6 Snow
Leopard 10.7 Lion 10.8 Mountain Lion 10.9 Mavericks 10.10 Yosemite 10.11 El Capitan 10.12 Sierra 10.13 High Sierra Applications Automator Calculator Calendar
Chess Contacts Dashboard Dictionary DVD Player FaceTime Finder Game Center Grapher iTunes ( version history )
</item 20>
=== END ITEM id=a5fef5a8d910ce6d ===

=== ITEM id=e26dabf800a9ab81 ===
Gold sentences and facts:
Sentence 0:  The first of the books was optioned by Universal Pictures after a bidding war over the manuscript.
  Fact 0.0: The first of the books was optioned by Universal Pictures.
  Fact 0.1: The option followed a bidding war over the manuscript.
Sentence 1:  The company was founded in 1912 by Carl Laemmle, Mark Dintenfass, Charles O. Baumann, Adam Kessel, Pat Powers, William Swanson, David Horsley, Robert H. Cochrane, and Jules Brulatour, and is the oldest surviving film studio in the United States, the world's fourth oldest after Gaumont, Pathé and Nordisk Film, and the oldest in terms of the overall film market .
  Fact 1.0: The company was founded in 1912.
  Fact 1.1: The company was founded by Carl Laemmle, Mark Dintenfass, Charles O. Baumann, Adam Kessel, Pat Powers, William Swanson, David Horsley, Robert H. Cochrane, and Jules Brulatour.
  Fact 1.2: The company is the oldest surviving film studio in the United States.
  Fact 1.3: The company is the world's fourth oldest film studio, after Gaumont, Pathé and Nordisk Film.
  Fact 1.4: The company is the oldest film studio in terms of the overall film market.

Retrieved items:
<item 1>
The entries profile publishers, periodicals, and literary figures: Random House imprints Villard and Simon & Schuster; Macedonian weekly *Makedonsko Sonce*;
Nepalese regent and pioneering author Queen Tripurasundari; print-on-demand firm Mimeo; stamp reference Minkus; radical Black British publisher
Bogle-L’Ouverture; spiritual media company Sounds True; historical reprint specialist Applewood; podsafe music network PMN; speculative-fiction zine *LC
</item 1>

<item 2>
Simon &amp; Schuster
Simon & Schuster, Inc. ( ), a subsidiary of CBS Corporation, is an American publishing company founded in New York City in 1924 by Richard Simon and Max
Schuster.

 As of 2016, Simon & Schuster publishes 2,000 titles annually under 35 different imprints.
</item 2>

<item 3>
Some Kind of Fairy Tale
Some Kind of Fairy Tale is a 2012 novel by the British author Graham Joyce.

 A work of speculative fiction, it won the British Fantasy Society's Fantasy Novel of the Year award (the Robert Holdstock Award) in 2013.

 Film rights to the novel have been sold and a potential movie is in the development stage.
</item 3>

<item 4>
Jason Sizemore
Jason Sizemore is an American writer and editor based in Lexington, Kentucky.

 He is the owner and managing editor of Apex Publications.

 He was born in Big Creek, KY (pop.

 400).

 He was the editor and publisher of "Apex Digest", a quarterly science fiction and horror digest that ran for 12 issues between 2005 and 2008.

 As the publisher/managing editor of "Apex Magazine", he was nominated for the Hugo Award in the semiprozine category in 2012, 2013 and 2014.

 As a writer he has published several stories in genre magazines.

 His first short story collection, "Irredeemable", was published in April, 2014.
</item 4>

<item 5>
Sounds True
Sounds True is a multimedia publishing company founded in 1985 by Tami Simon, with the mission of disseminating spiritual wisdom.

 The company is based in Louisville, Colorado, near Boulder, Colorado.

 The company publishes over 800 spoken-word audio and music recordings, books, multimedia learning resources, and online educational programs from those
prominent in the fields of spirituality, psychology, health, and healing, including NY-Times bestselling authors Eckhart Tolle, Pema Chodron, Geneen Roth, Jon
Kabat-Zinn, Clarissa Pinkola Estés, Andrew Weil, Brené Brown, and Caroline Myss.

 The company organizes and hosts an annual event, dedicated to personal growth and spiritual transformation, called The Wake Up Festival, in August of each
year, in Estes Park, Colorado.
</item 5>

<item 6>
Two Rivers Press
Two Rivers Press is an independent publishing house, based in the English town of Reading.

 Two Rivers Press was founded in 1994 by Peter Hay (1951–2003), a local artist.

 Its name reflects his enthusiasm for the town and its two rivers, the Kennet and the Thames, and its intention to explore "the place where art and history
meet".

 The name also gives a clue to the origins of the company in the, ultimately successful, opposition to Reading's proposed "Cross-Town Route", a road scheme that
would have seriously impacted the point at which the two rivers meet.
</item 6>

<item 7>
List of The Simpsons comics
The following is a list of comic book series based on the animated TV show The Simpsons and published by Bongo Comics in the United States.

 The first comic strips based on "The Simpsons" appeared in 1991 in the magazine "Simpsons Illustrated" (not to be confused with the comic publications from
2012 bearing the same name), which was a companion magazine to the show.

 The comic strips were popular and a one-shot comic book entitled "Simpsons Comics and Stories", containing three different stories, was released in 1993 for
the fans.

 The book was a success and due to this, the creator of "The Simpsons", Matt Groening, and his companions Bill Morrison, Mike Rote, Steve Vance and Cindy Vance
created the publishing company Bongo Comics.

 By the end of 1993, Bongo was publishing four titles: "Simpsons Comics", "Bartman", "Radioactive Man" and "Itchy & Scratchy Comics".
</item 7>

<item 8>
Bumble and bumble
Bumble and bumble Products, LLC is one of 27 brands owned by Estée Lauder Companies, Inc.

 It was founded as a New York City hair salon in 1977 by hairdresser and entrepreneur Michael Gordon.

 The company operates two flagship salons in Manhattan: a midtown location on East 56th Street and on the top two floors of The House of Bumble in the
Meatpacking District.
</item 8>

<item 9>
Applewood Books
Applewood Books is a book publishing company founded by Phil Zuckerman in 1976.

 They specialize in publishing exacting recreations of historic books, including complex reprints of children's art and pop-up books and other books published
by methods which duplicate antique publishing techniques.

 They have more than 2000 titles in print.

 In recent years, the company has been working to increase the number of reprints it publishes.

 In 2007, the company published over 300 titles.
</item 9>

<item 10>
Joshua Bloom
Joshua Simon Bloom (born June 8, 1974 in Washington, D.C.) is an American astrophysicist, full professor of astronomy at the University of California, Berkeley,
and was the CTO and co-founder of the machine-learning company wise.io (acquired by General Electric, 2016).

 He received a Bachelor of Arts in astronomy and astrophysics and physics from the Harvard College in 1996, an M.Phil from Cambridge University in 1997, and a
PhD in astronomy from the California Institute of Technology in 2002.

 He was a Junior Fellow of the Harvard Society of Fellows from 2002 to 2005.

 His astronomy research focuses on gamma-ray bursts and other astrophysical transients such as supernovae and tidal disruption events.

 He is author of the book "What Are Gamma-Ray Bursts?"

 published by Princeton University Press in 2011.
</item 10>

<item 11>
Bogle-L'Ouverture Publications
Bogle-L’Ouverture Publications (BLP) is a radical London-based publishing company founded in 1968 by Guyanese activists Jessica Huntley (23 February 1927 – 13
October 2013) and Eric Huntley (born 25 September 1929).

 Named in honour of two outstanding liberation fighters in Caribbean history, Toussaint L'Ouverture and Paul Bogle, the company began operating during a period
in the UK when "books by Black authors or written with a sympathetic view of Black people’s history and culture were rare in mainstream bookshops in the UK."

 Alongside New Beacon Books (founded in 1966) and Allison & Busby (founded in 1967), BLP was one of the first black-owned independent publishing companies in
the UK.

 BLP has been described as "a small, unorthodox, self-financing venture that brought a radical perspective to non-fiction, fiction, poetry and children's
books."
</item 11>

<item 12>
Mike Long (American businessman)
and returning it to profitability.

 Touching on his experience of bringing about the initial public offerings of web-based businesses, Long would say that investors needed to be presented "with
an entirely new face every few months," and that "the only way to run one of these Silicon Valley companies was to forget everything you'd learned outside of
Silicon Valley."
</item 12>

<item 13>
Francis Tresham (game designer)
Francis Tresham is a United Kingdom-based board game designer who has been producing board games since the early 1970s.

 Tresham founded and ran games company Hartland Trefoil (founded 1971), a company well known for its "Civilization" board game, until its sale to MicroProse in
1997.

 His "1829" game was the first of the "18xx" board game series and some of his board games have inspired Sid Meier computer games such as "Railroad Tycoon".
</item 13>

<item 14>
E.J. Carroll (1874–1931), Australian film producer and cinema exhibitor, helped establish Birch, Carroll and Coyle. Jack Bickham wrote 75 novels; *The Apple
Dumpling Gang* (1971) inspired a film. The 1742 Guarneri violin “Lord Wilton” was played by Menuhin and sold for $6 million in 1999. The Gears’ *First North
Americans* novels explore prehistoric cultures. Musicologist John When
</item 14>

<item 15>
John Dunning (film producer)
John Dunning (April 27, 1927–September 19, 2011) was a pioneering Canadian film producer from Montreal who co-founded the Canadian film production company
Cinépix and produced early works by notable Canadian directors David Cronenberg and Ivan Reitman.

 Dunning launched Cinépix with partner André Link in Montreal in the early 1960s.

 Their biggest commercial success—and the first Canadian box office hit—came with Reitman’s "Meatballs" (1979).
</item 15>

<item 16>
Geoffrey Rush
Geoffrey Roy Rush {'1': ", '2': ", '3': ", '4': "} (born 6 July 1951) is an Australian actor and film producer.

 Rush is the youngest amongst the few people who have won the "Triple Crown of Acting": the Academy Award, the Primetime Emmy Award, and the Tony Award.

 He has won one Academy Award for acting (from four nominations), three British Academy Film Awards (from five nominations), two Golden Globe Awards and four
Screen Actors Guild Awards. Rush is the founding President of the Australian Academy of Cinema and Television Arts and was named the 2012 Australian of the
Year.

 He is also the first actor to win the Academy Award, BAFTA Award, Critics' Choice Movie Award, Golden Globe Award, and Screen Actors Guild Award for a single
performance in film for his performance in "Shine" (1996).
</item 16>

<item 17>
Simon Bent
Simon Bent is a British screenwriter and playwright, notable for work including BBC TV drama "" (2006), the screenplay for the feature film "Christie Malry's
Own Double-Entry" (2000), and the Joe Orton biographical play "Prick Up Your Ears" based on John Lahr's book.
</item 17>

<item 18>
Damien Broderick
Damien Francis Broderick (born 22 April 1944) is an Australian science fiction and popular science writer and editor of some 70 books.

 His science fiction novel "The Dreaming Dragons" (1980) introduced the trope of the generation time machine, his "The Judas Mandala" (1982) contains the first
appearance of the term "virtual reality," and his 1997 popular science book The Spike was the first to investigate the technological Singularity in detail.
</item 18>

<item 19>
Field Enterprises
Field Enterprises was a private holding company founded on August 31, 1944, by Marshall Field III and others whose main asset was the "Chicago Sun".

 That same year the company acquired the book publishers Simon & Schuster and Pocket Books.
</item 19>

<item 20>
Simon Bloom
Simon Bloom is a series of young adult novels by Michael Reisman.

 Set in the fictional town of Lawnville, New Jersey, it is about a boy who finds a book that lets him control the laws of physics.

 The first of the books was optioned by Universal Pictures after a bidding war over the manuscript.
</item 20>
=== END ITEM id=e26dabf800a9ab81 ===

=== ITEM id=6bce2dd7a453b595 ===
Gold sentences and facts:
Sentence 0: Gunnar Eric Nelson (born September 20, 1967) is an American musician, singer, and songwriter and international multi-platinum recording artist.
  Fact 0.0: Gunnar Eric Nelson was born on September 20, 1967.
  Fact 0.1: Gunnar Eric Nelson is an American musician.
  Fact 0.2: Gunnar Eric Nelson is an American singer.
  Fact 0.3: Gunnar Eric Nelson is an American songwriter.
  Fact 0.4: Gunnar Eric Nelson is an international multi-platinum recording artist.
Sentence 1: Florence Leontine Mary Welch (born 28 August 1986) is an English musician, singer and songwriter, best known as the vocalist of indie rock band Florence and the Machine.
  Fact 1.0: Florence Leontine Mary Welch was born on 28 August 1986.
  Fact 1.1: Florence Leontine Mary Welch is an English musician.
  Fact 1.2: Florence Leontine Mary Welch is an English singer.
  Fact 1.3: Florence Leontine Mary Welch is an English songwriter.
  Fact 1.4: Florence Leontine Mary Welch is best known as the vocalist of the indie rock band Florence and the Machine.

Retrieved items:
<item 1>
Raindancer
Raindancer was an electroacoustic rock band formed in Newport, Wales in the early 1990s.

 The band featured Grant Nicholas and Jon Lee, who later became founding members of Feeder.
</item 1>

<item 2>
Gaahl
Kristian Eivind Espedal (born 7 August 1975), better known by his stage name Gaahl, is a Norwegian vocalist and artist.

 He is best known as the former frontman of Norwegian black metal band Gorgoroth.

 He is also the founder and frontman of Trelldom and Gaahlskagg.

 Since leaving Gorgoroth he has been involved with God Seed, Wardruna, and Gaahls Wyrd.

 He was the focus of the documentary "True Norwegian Black Metal" and also appeared in the film "Flukt".
</item 2>

<item 3>
Rachel Willis-Sørensen
Rachel Willis-Sørensen (born 1984) is an American operatic soprano.

 She was a winner of the Metropolitan Opera National Council Auditions in 2010.

 In 2014, she won first prize, the Birgit Nilsson Prize, and the Zarzuela Prize of the Operalia competition.

 Other awards include first place in the 2009 Eleanor McCollum Competition for Young Singers in Houston and the 2010 Sara Tucker Grant from the Richard Tucker
Music Foundation.
</item 3>

<item 4>
Florence and the Machine
Florence and the Machine (stylised as Florence + the Machine) are an English indie rock band that formed in London in 2007, consisting of lead singer Florence
Welch, keyboardist Isabella Summers, and a collaboration of other artists.

 The band's music received praise across the media, especially from the BBC, which played a large part in their rise to prominence by promoting Florence and the
Machine as part of "BBC Introducing".

 At the 2009 Brit Awards they received the Brit Awards "Critics' Choice" award.

 The band's music is renowned for its dramatic and eccentric production and also Welch's powerful vocal performances.
</item 4>

<item 5>
Lungs (album)
Lungs is the debut studio album by English indie rock band Florence and the Machine, released on 3 July 2009 on Island Records.

 Frontwoman Florence Welch experimented with and honed the album's sound with bandmate Isabella Summers, while also collaborating with five record producers
including James Ford, Paul Epworth, Steve Mackey.

 The music on "Lungs" established Florence and the Machine as an internationally successful rock act, and also featured the group's successful mix of string
arrangements centered around Welch's vocal prowess.
</item 5>

<item 6>
Florence Welch
Florence Leontine Mary Welch (born 28 August 1986) is an English musician, singer and songwriter, best known as the vocalist of indie rock band Florence and the
Machine.
</item 6>

<item 7>
Gwendolyn Elaine Armstrong
Gwendolyn Elaine Armstrong was a black Mississippi pioneer in the Civil Rights Movement.

 In September, 1965, she and Raylawni Branch, both local natives, integrated the University of Southern Mississippi at Hattiesburg.

 They thus completed the process of breaking the segregation barriers at Mississippi’s universities which had been begun by Clyde Kennard at (then) Mississippi
Southern College (1956–61) and carried forward by James Meredith at the University of Mississippi (September, 1962) and Richard Holmes at Mississippi State
University (July, 1965).
</item 7>

<item 8>
Lover to Lover
"Lover to Lover" is a song by English indie rock band Florence and the Machine.

 The song was released on 30 November 2012, as a digital download on iTunes as the fifth and final single from their second studio album "Ceremonials" (2011).

 The song was written by Florence Welch and Francis "Eg" White and produced by Paul Epworth.

 The Ceremonials Tour version of "Lover to Lover" is an edited version of the original with further production by Chris Hayden.

 The song became the band's first single to miss the top 200 in the UK Singles Chart.
</item 8>

<item 9>
Wish That You Were Here
"Wish That You Were Here" is a song by the English indie rock band Florence and the Machine, written by Florence Welch, Andrew Wyatt, and Emilie Haynie, and was
released on Island Records on 26 August 2016.

 The song was made available via digital download, and is featured on the soundtrack of the film "Miss Peregrine's Home for Peculiar Children" which was
directed by Tim Burton.

 Welch — a long-time fan of Burton's work — had expressed interest in collaborating with him long before the recording of "Wish That You Were Here" as they
shared similar artistic themes.

 Upon release, the composition was positively received by music critics and reached number 128 on the UK Singles Chart.
</item 9>

<item 10>
Spectrum (Say My Name)
"Spectrum" is a song by English indie rock band Florence and the Machine from their second studio album "Ceremonials" (2011).

 It was written by lead singer Florence Welch and Paul Epworth with production being handled by Epworth.

 The band premiered the song during a concert at Brooklyn's Creators Project on 15 October 2011, prior to the release of the album.

 The album version of "Spectrum" is a downtempo orchestral pop, R&B, krautrock and disco song.

 The accompanying music video for the song premiered on 30 May 2012.

 It was directed by David LaChapelle and John Byrne.
</item 10>

<item 11>
Grant Nicholas
Grantley Jonathan "Grant" Nicholas (born 12 November 1967) is a Welsh musician, best known as the lead singer and lead guitarist of the rock band Feeder.
</item 11>

<item 12>
Nelson (band)
Nelson is an American rock band founded by singer/songwriters Matthew and Gunnar Nelson (twin sons of Ricky Nelson and Kristin Nelson).

 The band achieved success during the early 1990s with their double platinum debut album "After the Rain", which featured the number-one hit "(Can't Live
Without Your) Love and Affection".
</item 12>

<item 13>
Warrel Dane
Warrel Dane (born March 7, 1969) is the lead singer of the American power metal band Sanctuary.

 He is also known as the former lead singer of currently inactive progressive metal band Nevermore.

 He is a natural baritone, though he was known for his high-pitched vocals with Serpent's Knight and on the first two Sanctuary albums.

 Later in his career, Dane became more notable for his distinctively deep, dramatic voice.
</item 13>

<item 14>
Shake It Out
"Shake It Out" is a song by English indie rock band Florence and the Machine, released as the first official single from their second studio album,
"Ceremonials" (2011).

 It was written by Florence Welch and Paul Epworth, while production was handled by Epworth.

 The song was digitally released in Australia on 14 September 2011, and it was available in the United States on 19 October.

 It had its radio debut on XFM on 14 September 2011 in the United Kingdom.

 Welch revealed that the song was written within an hour and according to her it talked about shaking the regrets and the things that were haunting her.
</item 14>

<item 15>
Ceremonials Tour
The Ceremonials Tour was the second concert tour by English indie rock band Florence and the Machine.

 The tour included performances at Music festivals because it is lead singer Florence Welch's favourite way to perform live.

 Welch had originally planned to spend over one year touring for "Ceremonials" (their previous tour lasted almost three and a half years) before announcing that
the December 2012 dates would be the final performances of the tour.

 On 25 February 2013 it was announced that Florence and the Machine would be playing at the Coke Live Music Festival in Poland on 10 August 2013, and on 26
March 2013 it was announced that the band would be playing at Chime for Change's "The Sound of Change Live" concert at London's Twickenham Stadium alongside
Beyoncé, Ellie Goulding and Haim, amongst others.
</item 15>

<item 16>
Gunnar Nelson (musician)
Gunnar Eric Nelson (born September 20, 1967) is an American musician, singer, and songwriter and international multi-platinum recording artist.
</item 16>

<item 17>
No Light, No Light
No Light, No Light is a song by English indie rock band Florence and the Machine from their second studio album, "Ceremonials" (2011).

 The song was written by band members Florence Welch and Isabella Summers while the production was handled by Paul Epworth.

 Island Records released the song as the second single from the album on 16 January 2012.

 The song was the first one written for the album in the band's tour bus in Amsterdam.

 Lyrically, in the song, Welch is expressing frustration about the state of her fragile relationship and she further tries to keep it together.

 "No Light, No Light" received positive reviews by music critics who generally praised Welch's vocals and the drum-led instrumentation.

 It was also placed on several critics' year-end lists of best singles.

 The song peaked at number fifty on the UK Singles Chart, the Irish Singles Chart and number thirty nine on the US "Billboard" Alternative Songs chart.
</item 17>

<item 18>
What the Water Gave Me (song)
"What the Water Gave Me" is a song by English indie rock band Florence and the Machine from their second studio album "Ceremonials" (2011).

 The song was written by lead singer Florence Welch and Francis "Eg" White, and produced by Paul Epworth.

 It was released on 23 August 2011 as the first promotional single from "Ceremonials".

 After the band performed the song in Berkeley, California on 12 June 2011, the studio version premiered on Florence and the Machine's official website.

 Welch decided to name the song "What the Water Gave Me" after seeing a Frida Kahlo painting of the same name.

 During an interview, she confirmed that the song was inspired by English writer Virginia Woolf.
</item 18>

<item 19>
Sweet Nothing
"Sweet Nothing" is a song by Scottish recording artist and record producer Calvin Harris from his third studio album, "18 Months" (2012).

 It features vocals from Florence and the Machine singer Florence Welch.

 Harris previously worked with the band in a remix of their single, "Spectrum" (2012).

 While recording "18 Months", Harris expressed interest in working with Welch.

 He mentioned that it was not easy and he had to chase her, due to schedule conflicts.

 Welch accepted his invitation and the two recorded "Sweet Nothing".

 The track premiered on "The Chris Moyles Show" on BBC Radio 1 on 28 August 2012 and was later released as the fifth single from the album on 12 October 2012.
</item 19>

<item 20>
Never Let Me Go (Florence and the Machine song)
"Never Let Me Go" is a song by English indie rock band Florence and the Machine from their second studio album, "Ceremonials" (2011).

 The song was written by Florence Welch and Paul Epworth while production was handled by Epworth.

 Island Records released the song as the third single from the album on 30 March 2012.

 The band first premiered the song during one of their concerts before the release of the album on 15 October 2011.

 A Clams Casino remix of the song was placed on the 12" white vinyl single which was available for pre-order on 22 March 2012.
</item 20>
=== END ITEM id=6bce2dd7a453b595 ===
