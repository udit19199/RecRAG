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

=== ITEM id=ae980d32495cf43c ===
Gold sentences and facts:
Sentence 0: The third generation began including a 30-pin dock connector, allowing for FireWire or USB connectivity. This provided better compatibility with non-Apple machines, as most of them did not have FireWire ports at the time. Eventually Apple began shipping iPods with USB cables instead of FireWire, although the latter was available separately. As of the first-generation iPod Nano and the fifth-generation iPod Classic, Apple discontinued using FireWire for data transfer (while still allowing for use of FireWire to charge the device) in an attempt to reduce cost and form factor. As of the second-generation iPod Touch and the fourth-generation iPod Nano, FireWire charging ability has been removed. The second-, third-, and fourth-generation iPod Shuffle uses a single 3.5 mm minijack phone connector which acts as both a headphone jack and a data port for the dock.
  Fact 0.0: The third generation of the iPod began including a 30-pin dock connector.
  Fact 0.1: The 30-pin dock connector allowed for FireWire or USB connectivity.
  Fact 0.2: The 30-pin dock connector provided better compatibility with non-Apple machines.
  Fact 0.3: Most non-Apple machines did not have FireWire ports at the time.
  Fact 0.4: Eventually Apple began shipping iPods with USB cables instead of FireWire.
  Fact 0.5: FireWire cables were still available separately for iPods.
  Fact 0.6: As of the first-generation iPod Nano and the fifth-generation iPod Classic, Apple discontinued using FireWire for data transfer.
  Fact 0.7: As of the first-generation iPod Nano and the fifth-generation iPod Classic, Apple still allowed FireWire to charge the device.
  Fact 0.8: Apple discontinued FireWire data transfer on those models in an attempt to reduce cost and form factor.
  Fact 0.9: As of the second-generation iPod Touch and the fourth-generation iPod Nano, FireWire charging ability has been removed.
  Fact 0.10: The second-, third-, and fourth-generation iPod Shuffle uses a single 3.5 mm minijack phone connector.
  Fact 0.11: On the second-, third-, and fourth-generation iPod Shuffle, the single 3.5 mm minijack acts as both a headphone jack and a data port for the dock.
Sentence 1: The original USB 1.0 specification, which was introduced in January 1996, defined data transfer rates of 1.5 Mbit/s "Low Speed" and 12 Mbit/s "Full Speed". Microsoft Windows 95, OSR 2.1 provided OEM support for the devices. The first widely used version of USB was 1.1, which was released in September 1998. The 12 Mbit/s data rate was intended for higher-speed devices such as disk drives, and the lower 1.5 Mbit/s rate for low data rate devices such as joysticks. Apple Inc.'s iMac was the first mainstream product with USB and the iMac's success popularized USB itself. Following Apple's design decision to remove all legacy ports from the iMac, many PC manufacturers began building legacy-free PCs, which led to the broader PC market using USB as a standard.
  Fact 1.0: The original USB 1.0 specification was introduced in January 1996.
  Fact 1.1: The original USB 1.0 specification defined data transfer rates of 1.5 Mbit/s 'Low Speed'.
  Fact 1.2: The original USB 1.0 specification defined data transfer rates of 12 Mbit/s 'Full Speed'.
  Fact 1.3: Microsoft Windows 95, OSR 2.1 provided OEM support for USB devices.
  Fact 1.4: The first widely used version of USB was 1.1.
  Fact 1.5: USB 1.1 was released in September 1998.
  Fact 1.6: The 12 Mbit/s data rate was intended for higher-speed devices such as disk drives.
  Fact 1.7: The 1.5 Mbit/s data rate was intended for low data rate devices such as joysticks.
  Fact 1.8: Apple Inc.'s iMac was the first mainstream product with USB.
  Fact 1.9: The iMac's success popularized USB itself.
  Fact 1.10: Apple removed all legacy ports from the iMac.
  Fact 1.11: Following Apple's removal of all legacy ports from the iMac, many PC manufacturers began building legacy-free PCs.
  Fact 1.12: The move to legacy-free PCs led to the broader PC market using USB as a standard.

Retrieved items:
<item 1>
USB
A group of seven companies began the development of USB in 1994: Compaq, DEC, IBM, Intel, Microsoft, NEC, and Nortel. The goal was to make it fundamentally
easier to connect external devices to PCs by replacing the multitude of connectors at the back of PCs, addressing the usability issues of existing interfaces,
and simplifying software configuration of all devices connected to USB, as well as permitting greater data rates for external devices. A team including Ajay
Bhatt worked on the standard at Intel; the first integrated circuits supporting USB were produced by Intel in 1995.
</item 1>

<item 2>
USB
The design architecture of USB is asymmetrical in its topology, consisting of a host, a multitude of downstream USB ports, and multiple peripheral devices
connected in a tiered-star topology. Additional USB hubs may be included in the tiers, allowing branching into a tree structure with up to five tier levels. A
USB host may implement multiple host controllers and each host controller may provide one or more USB ports. Up to 127 devices, including hub devices if
present, may be connected to a single host controller. USB devices are linked in series through hubs. One hub—built into the host controller—is the root hub.
</item 2>

<item 3>
Hypertext Transfer Protocol
Development of HTTP was initiated by Tim Berners-Lee at CERN in 1989. Development of HTTP standards was coordinated by the Internet Engineering Task Force
(IETF) and the World Wide Web Consortium (W3C), culminating in the publication of a series of Requests for Comments (RFCs). The first definition of HTTP/1.1,
the version of HTTP still in common use, occurred in RFC 2068 in 1997, although this was made obsolete by RFC 2616 in 1999 and then again by the RFC 7230 family
of RFCs in 2014.
</item 3>

<item 4>
IPod
On June 11, 2006, the British tabloid The Mail on Sunday reported that iPods are mainly manufactured by workers who earn no more than US$50 per month and work
15-hour shifts. Apple investigated the case with independent auditors and found that, while some of the plant's labour practices met Apple's Code of Conduct,
others did not: employees worked over 60 hours a week for 35% of the time, and worked more than six consecutive days for 25% of the time.
</item 4>

<item 5>
IPod
Apple introduced a new 8-pin dock connector, named Lightning, on September 12, 2012 with their announcement of the iPhone 5, the fifth generation iPod Touch,
and the seventh generation iPod Nano, which all feature it. The new connector replaces the older 30-pin dock connector used by older iPods, iPhones, and iPads.
Apple Lightning cables have pins on both sides of the plug so it can be inserted with either side facing up.
</item 5>

<item 6>
IPod
iPods have also gained popularity for use in education. Apple offers more information on educational uses for iPods on their website, including a collection of
lesson plans. There has also been academic research done in this area in nursing education and more general K-16 education. Duke University provided iPods to
all incoming freshmen in the fall of 2004, and the iPod program continues today with modifications. Entertainment Weekly put it on its end-of-the-decade,
"best-of" list, saying, "Yes, children, there really was a time when we roamed the earth without thousands of our favorite jams tucked comfortably into our hip
pockets. Weird."
</item 6>

<item 7>
IPod Nano
Apple updated the Nano again on September 5, 2007. It also is the most like the iPod Classic. The third - generation Nano featured a 2 - inch (51 mm) QVGA (320
x 240) screen and a shorter, wider, heavier design, with new colors. New features included browsing via Cover Flow, a new user interface, video playback, and
support for new iPod Games. Users had to repurchase games bought a month before the debut of the new iPod as they were not supported. The Nano was announced in
a 4 GB version coming in silver and an 8 GB version coming in silver, turquoise, mint green, black, and Product Red. The battery lasted for approx. 24 hours on
audio playback and approx. 5 hours on video playback. On January 22, 2008, Apple released a pink version of the 8 GB iPod Nano.
</item 7>

<item 8>
IPod
The first generation iPod Nano may overheat and pose a health and safety risk. Affected iPod Nanos were sold between September 2005 and December 2006. This is
due to a flawed battery used by Apple from a single battery manufacturer. Apple recommended that owners of affected iPod Nanos stop using them. Under an Apple
product replacement program, affected Nanos were replaced with current generation Nanos free of charge.
</item 8>

<item 9>
IOS version history
Current versions Version Build Processor support Application support Kernel Release date Device end - of - life iPad iPhone iPod Touch 3.1. 3 7E18 32 - bit ARM
Feb 2, 2010 N / A 1st gen 4.2. 1 8C148 Nov 22, 2010 3G 5.1. 1 9B206 May 7, 2012 1st gen N / A 6.1. 6 10B500 Feb 21, 2014 N / A 3GS 7.1. 2 11D257 32 / 64 - bit
ARM Jun 30, 2014 N / A 9.3. 5 13G36 Aug 25, 2016 2, 3, Mini 1 4S 5 10.3. 3 14G60 Jul 19, 2017 5, 5C N / A 11.4.
</item 9>

<item 10>
USB
A unit load is defined as 100 mA in USB 1.x and 2.0, and 150 mA in USB 3.0. A device may draw a maximum of five unit loads from a port in USB 1.x and 2.0 (500
mA), or six unit loads in USB 3.0 (900 mA). There are two types of devices: low-power and high-power. A low-power device (such as a USB HID) draws at most
one-unit load, with minimum operating voltage of 4.4 V in USB 2.0, and 4 V in USB 3.0. A high-power device draws, at most, the maximum number of unit loads the
standard permits. Every device functions initially as low-power (including high-power functions during their low-power enumeration phases), but may request
high-power, and get it if available on the providing bus.
</item 10>

<item 11>
Microsoft Windows version history
Microsoft Windows was announced by Bill Gates on November 10, 1983. Microsoft introduced Windows as a graphical user interface for MS - DOS, which had been
introduced a couple of years earlier. In the 1990s, the product line evolved from an operating environment into a fully complete, modern operating system over
two lines of development, each with their own separate codebase.
</item 11>

<item 12>
IPod
In September 2006, the iTunes Store began to offer additional games for purchase with the launch of iTunes 7, compatible with the fifth generation iPod with
iPod software 1.2 or later. Those games were: Bejeweled, Cubis 2, Mahjong, Mini Golf, Pac-Man, Tetris, Texas Hold 'Em, Vortex, Asphalt 4: Elite Racing and Zuma.
Additional games have since been added. These games work on the 6th and 5th generation iPod Classic and the 5th and 4th generation iPod Nano.
</item 12>

<item 13>
USB
Though most computers since mid-2004 can boot from USB mass storage devices, USB is not intended as a primary bus for a computer's internal storage. Buses such
as Parallel ATA (PATA or IDE), Serial ATA (SATA), or SCSI fulfill that role in PC class computers. However, USB has one important advantage, in that it is
possible to install and remove devices without rebooting the computer (hot-swapping), making it useful for mobile peripherals, including drives of various kinds
(given SATA or SCSI devices may or may not support hot-swapping).
</item 13>

<item 14>
IPod
Apple did not develop the iPod software entirely in-house, instead using PortalPlayer's reference platform based on two ARM cores. The platform had rudimentary
software running on a commercial microkernel embedded operating system. PortalPlayer had previously been working on an IBM-branded MP3 player with Bluetooth
headphones. Apple contracted another company, Pixo, to help design and implement the user interface under the direct supervision of Steve Jobs. As development
progressed, Apple continued to refine the software's look and feel. Starting with the iPod Mini, the Chicago font was replaced with Espy Sans. Later iPods
switched fonts again to Podium Sans—a font similar to Apple's corporate font, Myriad. iPods with color displays then adopted some Mac OS X themes like Aqua
progress bars, and brushed metal meant to evoke a combination lock. In 2007, Apple modified the iPod interface again with the introduction of the
sixth-generation iPod Classic and third-generation iPod Nano by changing the font to Helvetica and, in most cases, splitting the screen in half by displaying
the menus on the left and album artwork, photos, or videos on the right (whichever was appropriate for the selected item).
</item 14>

<item 15>
IOS version history
Current versions Version Build Processor support Application support Kernel Release date Device end - of - life iPad iPhone iPod Touch 3.1. 3 7E18 32 - bit ARM
32 - bit ARM 32 - bit 000000002010 - 02 - 02 - 0000 Feb 2, 2010 N / A 1st gen 4.2. 1 8C148 000000002010 - 11 - 22 - 0000 Nov 22, 2010 N / A 3G 5.1. 1 9B206
000000002012 - 05 - 07 - 0000 May 7, 2012 1st gen N / A 6.1. 6 10B500 000000002014 - 02 - 21 - 0000 Feb 21, 2014 N / A 3GS 7.1.
</item 15>

<item 16>
IPod
BMW released the first iPod automobile interface, allowing drivers of newer BMW vehicles to control an iPod using either the built-in steering wheel controls or
the radio head-unit buttons. Apple announced in 2005 that similar systems would be available for other vehicle brands, including Mercedes-Benz, Volvo, Nissan,
Toyota, Alfa Romeo, Ferrari, Acura, Audi, Honda, Renault, Infiniti and Volkswagen. Scion offers standard iPod connectivity on all their cars.
</item 16>

<item 17>
IPod
The games are in the form of .ipg files, which are actually .zip archives in disguise[citation needed]. When unzipped, they reveal executable files along with
common audio and image files, leading to the possibility of third party games. Apple has not publicly released a software development kit (SDK) for
iPod-specific development. Apps produced with the iPhone SDK are compatible only with the iOS on the iPod Touch and iPhone, which cannot run clickwheel-based
games.
</item 17>

<item 18>
Windows Vista
Windows Vista is an operating system that was produced by Microsoft for use on personal computers, including home and business desktops, laptops, tablet PCs and
media center PCs. Development was completed on November 8, 2006, and over the following three months, it was released in stages to computer hardware and
software manufacturers, business customers and retail channels. On January 30, 2007, it was released worldwide and was made available for purchase and download
from the Windows Marketplace; it is the first release of Windows to be made available through a digital distribution platform. The release of Windows Vista came
more than five years after the introduction of its predecessor, Windows XP, the longest time span between successive releases of Microsoft Windows desktop
operating systems.
</item 18>

<item 19>
VT100
The VT100 is a video terminal, introduced in August 1978 by Digital Equipment Corporation (DEC). It was one of the first terminals to support ANSI escape codes
for cursor control and other tasks, and added a number of extended codes for special features like controlling the status lights on the keyboard. This led to
rapid uptake of the ANSI standard, becoming the de facto standard for terminal emulators.
</item 19>

<item 20>
IOS version history
3 14G60 000000002017 - 07 - 19 - 0000 Jul 19, 2017 5, 5C N / A 11.3 15E216 / 15E218 64 - bit ARM 64 - bit ARM 64 - bit 000000002018 - 03 - 29 - 0000 Mar 29,
2018 N / A N / A N / A 11.4 Beta 2 15F5049c 000000002018 - 04 - 16 - 0000 Apr 16, 2018 N / A N / A N / A Legend: Discontinued Current Beta
</item 20>

<item 21>
I/O Controller Hub
I/O Controller Hub (ICH) is a family of Intel southbridge microchips used to manage data communications between a CPU and a motherboard, specifically Intel
chipsets based on the Intel Hub Architecture. It is designed to be paired with a second support chip known as a northbridge. As with any other southbridge, the
ICH is used to connect and control peripheral devices.
</item 21>

<item 22>
IPod
The third-generation iPod had a weak bass response, as shown in audio tests. The combination of the undersized DC-blocking capacitors and the typical
low-impedance of most consumer headphones form a high-pass filter, which attenuates the low-frequency bass output. Similar capacitors were used in the
fourth-generation iPods. The problem is reduced when using high-impedance headphones and is completely masked when driving high-impedance (line level) loads,
such as an external headphone amplifier. The first-generation iPod Shuffle uses a dual-transistor output stage, rather than a single capacitor-coupled output,
and does not exhibit reduced bass response for any load.
</item 22>

<item 23>
IPod Nano
The iPod Nano (stylized and marketed as iPod nano) is a portable media player designed and marketed by Apple Inc. The first generation model was introduced on
September 7, 2005, as a replacement for the iPod Mini, using flash memory for storage. The iPod Nano went through several differing models, or generations,
since its introduction. Apple discontinued the iPod Nano on July 27, 2017, citing lack of consumer interest in the product resulting in poor sales.
</item 23>

<item 24>
Microcomputer
In 1979, the launch of the VisiCalc spreadsheet (initially for the Apple II) first turned the microcomputer from a hobby for computer enthusiasts into a
business tool. After the 1981 release by IBM of its IBM PC, the term personal computer became generally used for microcomputers compatible with the IBM PC
architecture (PC compatible).
</item 24>

<item 25>
USB
In general, USB cables have only plugs on their ends, while hosts and devices have only receptacles. Hosts almost universally have Type-A receptacles, while
devices have one or another Type-B variety. Type-A plugs mate only with Type-A receptacles, and the same applies to their Type-B counterparts; they are
deliberately physically incompatible. However, an extension to the USB standard specification called USB On-The-Go (OTG) allows a single port to act as either a
host or a device, which is selectable by the end of the cable that plugs into the receptacle on the OTG-enabled unit. Even after the cable is hooked up and the
units are communicating, the two units may "swap" ends under program control. This capability is meant for units such as PDAs in which the USB link might
connect to a PC's host port as a device in one instance, yet connect as a host itself to a keyboard and mouse device in another instance.
</item 25>

<item 26>
USB
The original USB 1.0 specification, which was introduced in January 1996, defined data transfer rates of 1.5 Mbit/s "Low Speed" and 12 Mbit/s "Full Speed".
Microsoft Windows 95, OSR 2.1 provided OEM support for the devices. The first widely used version of USB was 1.1, which was released in September 1998. The 12
Mbit/s data rate was intended for higher-speed devices such as disk drives, and the lower 1.5 Mbit/s rate for low data rate devices such as joysticks. Apple
Inc.'s iMac was the first mainstream product with USB and the iMac's success popularized USB itself. Following Apple's design decision to remove all legacy
ports from the iMac, many PC manufacturers began building legacy-free PCs, which led to the broader PC market using USB as a standard.
</item 26>

<item 27>
USB flash drive
USB flash drives use the USB mass storage device class standard, supported natively by modern operating systems such as Windows, Linux, macOS and other Unix -
like systems, as well as many BIOS boot ROMs. USB drives with USB 2.0 support can store more data and transfer faster than much larger optical disc drives like
CD - RW or DVD - RW drives and can be read by many other systems such as the Xbox 360, PlayStation 3, DVD players, automobile entertainment systems, and in a
number of handheld devices such as smartphones and tablet computers, though the electronically similar SD card is better suited for those devices.
</item 27>

<item 28>
Palm (PDA)
Pilot was the name of the first generation of personal digital assistants manufactured by Palm Computing in 1996 (by then a division of U.S. Robotics).
</item 28>

<item 29>
PocketStation
The PocketStation is a Memory Card peripheral by Sony Computer Entertainment for the PlayStation home video game console. Categorized by Sony as a combination
of a Memory Card and a miniature personal digital assistant, the device features a monochrome liquid crystal display (LCD), infrared communication capability, a
real-time clock, built-in flash memory, and sound capability. To use the device's memory card functionality, it must be connected to a PlayStation through a
memory card slot. It was released exclusively in Japan on January 23, 1999.
</item 29>

<item 30>
The Wire
Television HBO Enterprises Release Original network HBO Picture format 480i (4: 3 SDTV) (original broadcast) 1080p (16: 9 HDTV) (2014 remaster) Audio format
Dolby Digital 5.1 Original release June 2, 2002 (2002 - 06 - 02) -- March 9, 2008 (2008 - 03 - 09) External links Website
</item 30>

<item 31>
Windows 98
The release of Windows 98 was preceded by a notable press demonstration at COMDEX in April 1998. Microsoft CEO Bill Gates was highlighting the operating
system's ease of use and enhanced support for Plug and Play (PnP). However, when presentation assistant Chris Capossela hot plugged a USB scanner in, the
operating system crashed, displaying a Blue Screen of Death. Bill Gates remarked after derisive applause and cheering from the audience, "That must be why we're
not shipping Windows 98 yet." Video footage of this event became a popular Internet phenomenon.
</item 31>

<item 32>
BMW 1 Series
The first generation was produced in hatchback, coupe and convertible body styles. Since the second generation (introduced in 2013), the coupé and convertible
models have been marketed as the 2 Series, therefore the 1 Series range no longer includes these body styles. A sedan model became available for the Chinese
market in 2017.
</item 32>

<item 33>
Windows NT
Windows NT is a family of operating systems produced by Microsoft, the first version of which was released on July 27, 1993. It is a processor-independent,
multiprocessing and multi-user operating system.
</item 33>

<item 34>
Apple TV
The second generation Apple TV was unveiled on September 1, 2010, and was the first to run on a variant of iOS. The device was now housed in a very small all -
black case, one - quarter the size of the original. The new model did away with an internal hard drive and had 8 GB internal flash storage, enough local storage
for buffering purposes; all media was now streamed, instead of synced. The new device could also stream rented content from iTunes and video from computers or
iOS devices via AirPlay. All content is drawn from online or locally connected sources.
</item 34>

<item 35>
USB
USB was designed to standardize the connection of computer peripherals (including keyboards, pointing devices, digital cameras, printers, portable media
players, disk drives and network adapters) to personal computers, both to communicate and to supply electric power. It has become commonplace on other devices,
such as smartphones, PDAs and video game consoles. USB has effectively replaced a variety of earlier interfaces, such as serial and parallel ports, as well as
separate power chargers for portable devices.
</item 35>

<item 36>
IPod
From the fifth-generation iPod on, Apple introduced a user-configurable volume limit in response to concerns about hearing loss. Users report that in the
sixth-generation iPod, the maximum volume output level is limited to 100 dB in EU markets. Apple previously had to remove iPods from shelves in France for
exceeding this legal limit. However, users that have bought a new sixth-generation iPod in late 2013 have reported a new option that allowed them to disable the
EU volume limit. It has been said that these new iPods came with an updated software that allowed this change. Older sixth-generation iPods, however, are unable
to update to this software version.
</item 36>

<item 37>
Philips CD-i
Nintendo and Philips had established an agreement to co-develop a CD-ROM enhancement for the Super Nintendo Entertainment System due to licensing disagreements
with Nintendo's previous partner Sony (an agreement that produced a prototype console called the SNES-CD). While Philips and Nintendo never released such a
CD-ROM add-on, Philips was still contractually allowed to continue using Nintendo characters.
</item 37>

<item 38>
IPod
Video games are playable on various versions of iPods. The original iPod had the game Brick (originally invented by Apple's co-founder Steve Wozniak) included
as an easter egg hidden feature; later firmware versions added it as a menu option. Later revisions of the iPod added three more games: Parachute, Solitaire,
and Music Quiz.
</item 38>

<item 39>
IOS version history
2 11D257 32 / 64 - bit ARM 32 / 64 - bit ARM 32 / 64 - bit 000000002014 - 06 - 30 - 0000 Jun 30, 2014 N / A N / A 9.3. 5 13G36 000000002016 - 08 - 25 - 0000 Aug
25, 2016 2, 3, Mini 1 4S 5 10.3.
</item 39>

<item 40>
IOS version history
1 15G77 64 - bit ARM Jul 9, 2018 N / A 12.0 Public beta 5 16A5345f Aug 7, 2018 Legend: Discontinued Current Beta
</item 40>

<item 41>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 41>

<item 42>
USB
Firstly conceived and still used today for optical storage devices (CD-RW drives, DVD drives, etc.), several manufacturers offer external portable USB hard disk
drives, or empty enclosures for disk drives. These offer performance comparable to internal drives, limited by the current number and types of attached USB
devices, and by the upper limit of the USB interface (in practice about 30 MB/s for USB 2.0 and potentially 400 MB/s or more for USB 3.0). These external drives
typically include a "translating device" that bridges between a drive's interface to a USB interface port. Functionally, the drive appears to the user much like
an internal drive. Other competing standards for external drive connectivity include eSATA, ExpressCard, FireWire (IEEE 1394), and most recently Thunderbolt.
</item 42>

<item 43>
USB
These and other differences reflect the differing design goals of the two buses: USB was designed for simplicity and low cost, while FireWire was designed for
high performance, particularly in time-sensitive applications such as audio and video. Although similar in theoretical maximum transfer rate, FireWire 400 is
faster than USB 2.0 Hi-Bandwidth in real-use, especially in high-bandwidth use such as external hard-drives. The newer FireWire 800 standard is twice as fast as
FireWire 400 and faster than USB 2.0 Hi-Bandwidth both theoretically and practically. However, Firewire's speed advantages rely on low-level techniques such as
direct memory access (DMA), which in turn have created opportunities for security exploits such as the DMA attack.
</item 43>

<item 44>
IPod
The third generation began including a 30-pin dock connector, allowing for FireWire or USB connectivity. This provided better compatibility with non-Apple
machines, as most of them did not have FireWire ports at the time. Eventually Apple began shipping iPods with USB cables instead of FireWire, although the
latter was available separately. As of the first-generation iPod Nano and the fifth-generation iPod Classic, Apple discontinued using FireWire for data transfer
(while still allowing for use of FireWire to charge the device) in an attempt to reduce cost and form factor. As of the second-generation iPod Touch and the
fourth-generation iPod Nano, FireWire charging ability has been removed. The second-, third-, and fourth-generation iPod Shuffle uses a single 3.5 mm minijack
phone connector which acts as both a headphone jack and a data port for the dock.
</item 44>

<item 45>
USB
Various connectors have been used for smaller devices such as digital cameras, smartphones, and tablet computers. These include the now-deprecated (i.e.
de-certified but standardized) mini-A and mini-AB connectors; mini-B connectors are still supported, but are not OTG-compliant (On The Go, used in mobile
devices). The mini-B USB connector was standard for transferring data to and from the early smartphones and PDAs. Both mini-A and mini-B plugs are approximately
3 by 7 mm; the mini-A connector and the mini-AB receptacle connector were deprecated on 23 May 2007.
</item 45>

<item 46>
Windows XP
Windows XP is a personal computer operating system produced by Microsoft as part of the Windows NT family of operating systems. It was released to manufacturing
on August 24, 2001, and broadly released for retail sale on October 25, 2001.
</item 46>

<item 47>
USB
The micro plug design is rated for at least 10,000 connect-disconnect cycles, which is more than the mini plug design. The micro connector is also designed to
reduce the mechanical wear on the device; instead the easier-to-replace cable is designed to bear the mechanical wear of connection and disconnection. The
Universal Serial Bus Micro-USB Cables and Connectors Specification details the mechanical characteristics of micro-A plugs, micro-AB receptacles (which accept
both micro-A and micro-B plugs), and micro-B plugs and receptacles, along with a standard-A receptacle to micro-A plug adapter.
</item 47>

<item 48>
USB
When a USB device is first connected to a USB host, the USB device enumeration process is started. The enumeration starts by sending a reset signal to the USB
device. The data rate of the USB device is determined during the reset signaling. After reset, the USB device's information is read by the host and the device
is assigned a unique 7-bit address. If the device is supported by the host, the device drivers needed for communicating with the device are loaded and the
device is set to a configured state. If the USB host is restarted, the enumeration process is repeated for all connected devices.
</item 48>

<item 49>
Database
As computers grew in speed and capability, a number of general-purpose database systems emerged; by the mid-1960s a number of such systems had come into
commercial use. Interest in a standard began to grow, and Charles Bachman, author of one such product, the Integrated Data Store (IDS), founded the "Database
Task Group" within CODASYL, the group responsible for the creation and standardization of COBOL. In 1971 the Database Task Group delivered their standard, which
generally became known as the "CODASYL approach", and soon a number of commercial products based on this approach entered the market.
</item 49>

<item 50>
Philips CD-i
Philips at first marketed CD-i as a family entertainment product, and avoided mentioning video games to not compete against game consoles. Early software
releases focused heavily on educational, music, and self-improvement titles, with only a few games, many of them adaptations of board games such as Connect
Four. However, the system was handily beaten in the market for multimedia devices by cheap low-end PCs, and the games were the best-selling software. By 1993
Philips encouraged MS-DOS and console developers to create games, introduced a $250 peripheral with more memory and support for full-motion video, and added to
new consoles a second controller port for multiplayer games.The attempts to develop a foothold in the games market were unsuccessful, as the system was designed
strictly as a multimedia player and thus was under-powered compared to other gaming platforms on the market in most respects. Earlier CD-i games included
entries in popular Nintendo franchises, although those games were not developed by Nintendo. Specifically, a Mario game (titled Hotel Mario), and three Legend
of Zelda games were released: Zelda: The Wand of Gamelon, Link: The Faces of Evil and Zelda's Adventure.
</item 50>
=== END ITEM id=ae980d32495cf43c ===

=== ITEM id=c2de50848db32110 ===
Gold sentences and facts:
Sentence 0: Aaron Spelling (April 22, 1923 – June 23, 2006) was an American film and television producer. Some of his works include the TV programs Charlie's Angels (1976–81), The Love Boat (1977–86), Hart to Hart (1979–84), Dynasty (1981–89), Beverly Hills, 90210 (1990–2000), 7th Heaven (1996–2007), and Charmed (1998–2006). He also served as producer of Mod Squad (1968-1973), The Rookies (1972-1976), and Sunset Beach (1997-1999).
  Fact 0.0: Aaron Spelling was born on April 22, 1923 and died on June 23, 2006.
  Fact 0.1: Aaron Spelling was an American film and television producer.
  Fact 0.2: Aaron Spelling's works include the TV program Charlie's Angels (1976–81).
  Fact 0.3: Aaron Spelling's works include the TV program The Love Boat (1977–86).
  Fact 0.4: Aaron Spelling's works include the TV program Hart to Hart (1979–84).
  Fact 0.5: Aaron Spelling's works include the TV program Dynasty (1981–89).
  Fact 0.6: Aaron Spelling's works include the TV program Beverly Hills, 90210 (1990–2000).
  Fact 0.7: Aaron Spelling's works include the TV program 7th Heaven (1996–2007).
  Fact 0.8: Aaron Spelling's works include the TV program Charmed (1998–2006).
  Fact 0.9: Aaron Spelling served as producer of Mod Squad (1968-1973).
  Fact 0.10: Aaron Spelling served as producer of The Rookies (1972-1976).
  Fact 0.11: Aaron Spelling served as producer of Sunset Beach (1997-1999).
Sentence 1: The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes, Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and was later syndicated to cable television for rebroadcast.
  Fact 1.0: The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film.
  Fact 1.1: The Wild Women of Chastity Gulch was directed by Philip Leacock.
  Fact 1.2: The Wild Women of Chastity Gulch starred Priscilla Barnes.
  Fact 1.3: The Wild Women of Chastity Gulch starred Lee Horsley.
  Fact 1.4: The Wild Women of Chastity Gulch starred Joan Collins.
  Fact 1.5: The Wild Women of Chastity Gulch starred Donny Osmond.
  Fact 1.6: The Wild Women of Chastity Gulch starred Morgan Brittany.
  Fact 1.7: The Wild Women of Chastity Gulch starred Lisa Whelchel.
  Fact 1.8: The Wild Women of Chastity Gulch was executive produced by Aaron Spelling.
  Fact 1.9: The Wild Women of Chastity Gulch premiered on ABC on October 31, 1982.
  Fact 1.10: The Wild Women of Chastity Gulch was later syndicated to cable television for rebroadcast.
Sentence 2: One key measure is the real median level, meaning half of households have income above that level and half below, adjusted for inflation. According to the Census, this measure was $59,039 in 2016, a record high. This was the largest two year percentage increase on record.
  Fact 2.0: The real median level is the level where half of households have income above it and half below, adjusted for inflation.
  Fact 2.1: According to the Census, the real median level was $59,039 in 2016.
  Fact 2.2: The real median level of $59,039 in 2016 was a record high.
  Fact 2.3: The 2016 real median level had the largest two year percentage increase on record.

Retrieved items:
<item 1>
Household income in the United States
One key measure is the real median level, meaning half of households have income above that level and half below, adjusted for inflation. According to the
Census, this measure was $59,039 in 2016, a record high. This was the largest two year percentage increase on record.
</item 1>

<item 2>
Philadelphia
According to the Census Bureau, the median household income in 2013 was $36,836, down 7.9 percent from 2008 when the median household income was $40,008 (in
2013 dollars). For comparison, the median household income among metropolitan areas was $60,482, down 8.2 percent in the same period, and the national median
household income was $55,250, down 7.0 percent from 2008. The city's wealth disparity is evident when neighborhoods are compared. Residents in Society Hill had
a median household income of $93,720 while residents in one of North Philadelphia's districts reported the lowest median household income, $14,185.
</item 2>

<item 3>
United States House of Representatives
As of December 2014, the annual salary of each Representative is $174,000. The Speaker of the House and the Majority and Minority Leaders earn more: $223,500
for the Speaker and $193,400 for their party leaders (the same as Senate leaders). A cost - of - living - adjustment (COLA) increase takes effect annually
unless Congress votes to not accept it. Congress sets members' salaries; however, the Twenty - seventh Amendment to the United States Constitution prohibits a
change in salary (but not COLA) from taking effect until after the next election of the whole House. Representatives are eligible for retirement benefits after
serving for five years. Outside pay is limited to 15% of congressional pay, and certain types of income involving a fiduciary responsibility or personal
endorsement are prohibited.
</item 3>

<item 4>
The Wild Women of Chastity Gulch
The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes,
Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and
was later syndicated to cable television for rebroadcast.
</item 4>

<item 5>
Wild Women
Wild Women is a 1918 American comedy western film directed by John Ford and featuring Harry Carey. The film is considered to be lost.
</item 5>

<item 6>
Household income in the United States
Another common measurement of personal income is the mean household income. Unlike the median household income, which divides all households in two halves, the
mean income is the average income earned by American households. In the case of mean income, the income of all households is divided by the number of all
households. The mean income is usually more affected by the relatively unequal distribution of income which tilts towards the top. As a result, the mean tends
to be higher than the median income, with the top earning households boosting it. Overall, the mean household income in the United States, according to the US
Census Bureau 2014 Annual Social and Economic Supplement, was $72,641.
</item 6>

<item 7>
Southampton
In January 2007, the average annual salary in the city was £22,267. This was £1,700 lower than the national average and £3,800 less than the average for the
South East.
</item 7>

<item 8>
Income in the United Kingdom
According to the OECD the average household net - adjusted disposable income per capita is $27,029 a year (in USD, ranked 14 / 36 OECD countries), the average
household net financial wealth per capita is estimated at $60,778 (in USD, ranked 8 / 36), and the average net - adjusted disposable income of the top 20% of
the population is an estimated $57,010 a year, whereas the bottom 20% live on an estimated $10,195 a year giving a ratio of 5.6 (in USD, ranked 25 / 36).
</item 8>

<item 9>
Economy of the United States
The nation's economy is fueled by abundant natural resources, a well - developed infrastructure, and high productivity. It has the second - highest total -
estimated value of natural resources, valued at $45 trillion in 2016. Americans have the highest average household and employee income among OECD nations, and
in 2010, they had the fourth - highest median household income, down from second - highest in 2007. The United States has held the world's largest national
economy (not including colonial empires) since at least the 1890s. It is the world's third - largest producer of oil and natural gas. In 2016, it was the
world's largest trading nation as well as its second - largest manufacturer, representing a fifth of the global manufacturing output. The U.S. also has both the
largest economy and the largest industrial sector, at 2005 prices according to the UNCTAD. The U.S. not only has the largest internal market for goods, but also
dominates the trade in services. U.S. total trade amounted to $4.92 trillion in 2016. Of the world's 500 largest companies, 134 are headquartered in the US.
</item 9>

<item 10>
Construction
In 2010 a salary survey revealed the differences in remuneration between different roles, sectors and locations in the construction and built environment
industry. The results showed that areas of particularly strong growth in the construction industry, such as the Middle East, yield higher average salaries than
in the UK for example. The average earning for a professional in the construction industry in the Middle East, across all sectors, job types and levels of
experience, is £42,090, compared to £26,719 in the UK. This trend is not necessarily due to the fact that more affluent roles are available, however, as
architects with 14 or more years experience working in the Middle East earn on average £43,389 per annum, compared to £40,000 in the UK. Some construction
workers in the US/Canada have made more than $100,000 annually, depending on their trade.
</item 10>
=== END ITEM id=c2de50848db32110 ===

=== ITEM id=69914b92557f5af5 ===
Gold sentences and facts:
Sentence 0: Papa Roach is an American rock band from Vacaville, California, formed in 1993. The original lineup consisted of lead vocalist Jacoby Shaddix, guitarist Jerry Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
  Fact 0.0: Papa Roach is an American rock band from Vacaville, California.
  Fact 0.1: Papa Roach was formed in 1993.
  Fact 0.2: The original lineup of Papa Roach consisted of lead vocalist Jacoby Shaddix.
  Fact 0.3: The original lineup of Papa Roach included guitarist Jerry Horton.
  Fact 0.4: The original lineup of Papa Roach included drummer Dave Buckner.
  Fact 0.5: The original lineup of Papa Roach included bassist Will James.
  Fact 0.6: The original lineup of Papa Roach included trombonist Ben Luther.
Sentence 1: Veoh is an Internet television company based in San Diego, California. It allows users to find and watch major studio content, independent productions and user-generated material. The company is a subsidiary of Israeli start-up Qlipso.
  Fact 1.0: Veoh is an Internet television company based in San Diego, California.
  Fact 1.1: Veoh allows users to find and watch major studio content.
  Fact 1.2: Veoh allows users to find and watch independent productions.
  Fact 1.3: Veoh allows users to find and watch user-generated material.
  Fact 1.4: Veoh is a subsidiary of Israeli start-up Qlipso.
Sentence 2: "Scars" is the second single from the band Papa Roach's fourth album, "Getting Away with Murder", and seventh released single in total. As with several of their other songs, Papa Roach has performed "Scars" live with Spanish lyrics.
  Fact 2.0: 'Scars' is the second single from Papa Roach's fourth album, 'Getting Away with Murder'.
  Fact 2.1: 'Scars' is the seventh released single by Papa Roach in total.
  Fact 2.2: Papa Roach has performed 'Scars' live with Spanish lyrics.
  Fact 2.3: As with several of their other songs, Papa Roach has performed 'Scars' live with Spanish lyrics.
Sentence 3: The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
  Fact 3.0: The city of San Diego had a population of 1,307,402 according to the 2010 census.
  Fact 3.1: San Diego covers a land area of 372.1 square miles (963.7 km2).
  Fact 3.2: The urban area of San Diego extends beyond the administrative city limits.
  Fact 3.3: The urban area of San Diego had a total population of 2,956,746.
  Fact 3.4: The urban area of San Diego is the third-largest urban area in California, after the Los Angeles and San Francisco metropolitan areas.
  Fact 3.5: The Los Angeles and San Francisco metropolitan areas, along with the Riverside–San Bernardino metropolitan area, are larger than the San Diego metropolitan area.
  Fact 3.6: The three metropolitan areas larger than San Diego's have a total population of 3,095,313 at the 2010 census.

Retrieved items:
<item 1>
Los Angeles Memorial Coliseum
The Los Angeles Memorial Coliseum is an American outdoor sports stadium located in the Exposition Park neighborhood of Los Angeles, California, United States.
The stadium serves as the home to the University of Southern California (USC) Trojans football team of the Pac - 12 Conference. It is also the temporary home of
the Los Angeles Rams of the National Football League (NFL). The Coliseum was home to the Rams from 1946 to 1979, when they moved to Anaheim Stadium in Anaheim,
and is serving as their home stadium again until the completion of Los Angeles Stadium at Hollywood Park in Inglewood. The facility had a permanent seating
capacity of 93,607 for USC football and Rams games, making it the largest football stadium in the Pac - 12 Conference and the NFL. USC, which operates and
manages the Coliseum, began a major renovation of the stadium in early 2018. During the renovation project the seating capacity will be 78,467. Once USC
completes the renovation in 2019, the seating capacity will be 77,500.
</item 1>

<item 2>
Los Angeles Memorial Coliseum
The Los Angeles Memorial Coliseum is an American outdoor sports stadium located in the Exposition Park neighborhood of Los Angeles, California, United States.
The stadium serves as the home to the University of Southern California (USC) Trojans football team, and as the temporary home of the Los Angeles Rams of the
National Football League (NFL). The Coliseum was home to the Rams from 1946 to 1979, when they moved to Anaheim Stadium in Anaheim, California, and is serving
as their home stadium again until the completion of Los Angeles Stadium at Hollywood Park in Inglewood, California. The facility has a permanent seating
capacity of 93,607 for USC football and Rams games, making it the largest football stadium in the Pac - 12 Conference and the NFL.
</item 2>

<item 3>
California
California (/ ˌkælɪˈfɔːrnjə, - niə / (listen) KAL - i - FORN - yə, - FOR - nee - ə) is a state in the Pacific Region of the United States. With 39.3 million
residents, California is the most populous state in the United States and the third most extensive by area. The state capital is Sacramento. The Greater Los
Angeles Area and the San Francisco Bay Area are the nation's second - and fifth-most populous urban regions, with 18.7 million and 8.8 million residents
respectively. Los Angeles is California's most populous city, and the country's second largest after New York City. California also has the nation's most
populous county, Los Angeles County; its largest county by area, San Bernardino County; and its fifth most densely populated county, San Francisco.
</item 3>

<item 4>
Southern California
Los Angeles (at 3.7 million people) and San Diego (at 1.3 million people), both in southern California, are the two largest cities in all of California (and two
of the eight largest cities in the United States). In southern California there are also twelve cities with more than 200,000 residents and 34 cities over
100,000 in population. Many of southern California's most developed cities lie along or in close proximity to the coast, with the exception of San Bernardino
and Riverside.
</item 4>

<item 5>
Southern California
Within southern California are two major cities, Los Angeles and San Diego, as well as three of the country's largest metropolitan areas. With a population of
3,792,621, Los Angeles is the most populous city in California and the second most populous in the United States. To the south and with a population of
1,307,402 is San Diego, the second most populous city in the state and the eighth most populous in the nation.
</item 5>

<item 6>
L.A. Guns
L.A. Guns are an American hard rock band from Los Angeles, California, formed in 1983. As of 2017, the lineup consists of Phil Lewis (lead vocals, rhythm
guitar), Tracii Guns (guitar), Michael Grant (guitar), Johnny Martin (bass, backing vocals) and Shane Fitzgibbon (drums). The first incarnation of the group was
formed by Tracii Guns in 1983 and merged with fellow Los Angeles group Hollywood Rose to form Guns N 'Roses in 1984. In 1985, the group was reformed by Guns and
singer Paul Black adding Mick Cripps and Nickey Alexander. Black would soon be replaced by former Girl singer Phil Lewis while former Faster Pussycat bassist
Kelly Nickels was added to the group. Later, Alexander would be replaced by former W.A.S.P. drummer Steve Riley with this being known as the ``classic lineup
''of L.A. Guns. They achieved moderate chart success in the late 1980s and early 1990s. However, the group went through numerous lineup changes (with Riley
being the most consistent member) and failed to regain mainstream attention.
</item 6>

<item 7>
Los Angeles Kings
The Los Angeles Kings are a professional ice hockey team based in Los Angeles. They are members of the Pacific Division of the Western Conference of the
National Hockey League (NHL). The team was founded on June 5, 1967, after Jack Kent Cooke was awarded an NHL expansion franchise for Los Angeles on February 9,
1966, becoming one of the six teams that began play as part of the 1967 NHL expansion. The Kings played their home games at The Forum in Inglewood, California,
a suburb of Los Angeles, for thirty - two years, until they moved to the Staples Center in Downtown Los Angeles at the start of the 1999 -- 2000 season.
</item 7>

<item 8>
Southern California
Professional sports teams in Southern California include teams from the NFL (Los Angeles Rams, San Diego Chargers); NBA (Los Angeles Lakers, Los Angeles
Clippers); MLB (Los Angeles Dodgers, Los Angeles Angels of Anaheim, San Diego Padres); NHL (Los Angeles Kings, Anaheim Ducks); and MLS (LA Galaxy).
</item 8>

<item 9>
Los Angeles Police Department
The Los Angeles Police Department (LAPD), officially the City of Los Angeles Police Department, is the Los Angeles police department. With 9,843 officers and
2,773 civilian staff, it is the third - largest municipal police department in the United States, after the New York City Police Department and the Chicago
Police Department. The department serves an area of 498 square miles (1,290 km) and a population of 4,030,904 people.
</item 9>

<item 10>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 10>
=== END ITEM id=69914b92557f5af5 ===
